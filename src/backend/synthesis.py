"""Synthesis and citation pipeline stages."""

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .evidence import select_passages
from .helpers import (
    canonical_url,
    clean_url,
    format_requirements,
    needs_continuation,
    strip_llm_artifacts,
)
from .llm import chat
from .models import DepthProfile, get_depth_profile
from .prompts import COMPLIANCE_CHECK, DEEPEN_SECTION, SYNTHESIS

logger = logging.getLogger(__name__)

_SRC_RE = re.compile(r"\[src:\s*([^\]]*)\]")
_URL_SPLIT_RE = re.compile(
    r"[;,\s]+(?=(?:src:\s*)?(?:https?|file|doc)://)|[;,]?\s+(?=(?:src:\s*)?[\w-]+(?:\.[\w-]+)+/)"
)
_BARE_URL_RE = re.compile(r"[\w-]+(?:\.[\w-]+)+(?:/|$)")
_END_MARKER = "<<END_OF_REPORT>>"

# Sections that summarise the report. They are short and lightly cited by nature.
_SUMMARY_HEADING_RE = re.compile(
    r"summary|overview|introduction|conclusion|recommendation|摘要|概述|引言|总结|结论|建议|要約|結論",
    re.IGNORECASE,
)


def _join_continuation(report: str, continuation: str) -> str:
    """Append a continuation without breaking the sentence it picks up from."""
    head, tail = report.rstrip(), continuation.strip()
    starts_block = re.match(r"(#{1,6} |[-*] |\d+\. |\||```)", tail)
    if starts_block or re.search(r"[.!?。！？:：|]$", head):
        return f"{head}\n\n{tail}"
    both_latin = head[-1:].isascii() and tail[:1].isascii()
    return f"{head} {tail}" if both_latin and tail[:1].isalnum() else head + tail


async def _continue_if_truncated(
    report: str,
    user_query: str,
    *,
    end_marker: str = "<<END_OF_REPORT>>",
    max_rounds: int = 6,
    cancel_event=None,
) -> str:
    """Continue a truncated synthesis report using explicit continuation prompts."""
    if not report or (end_marker and end_marker in report):
        return report

    tail_chars = 4000
    for round_idx in range(max_rounds):
        if cancel_event and cancel_event.is_set():
            raise asyncio.CancelledError("Research cancelled during synthesis continuation")
        if end_marker and end_marker in report:
            break
        if not needs_continuation(report, end_marker):
            break

        logger.info("Report truncated, continuing (round %s/%s)", round_idx + 1, max_rounds)
        tail = report[-tail_chars:]

        try:
            continuation = await chat(
                role="coordinator",
                messages=[{
                    "role": "system",
                    "content": (
                        "You are continuing a research report that was cut off mid-sentence. "
                        "Below is the LAST segment of the partial report. "
                        "Continue writing EXACTLY from where it stopped — do not add a "
                        "title, do not repeat any content, do not add preamble. "
                        "Write ONLY the continuation text seamlessly.\n\n"
                        f"The report topic is: {user_query}\n"
                        f"When you reach the end, write: {end_marker}"
                    ),
                }, {
                    "role": "user",
                    "content": f"Continue this incomplete report from its cutoff point:\n\n...{tail}",
                }],
                max_tokens=8192,
            )
            continuation = strip_llm_artifacts(continuation)
            if not continuation or len(continuation.strip()) < 30:
                tail_chars = min(8000, int(tail_chars * 1.5))
                if tail_chars > len(report):
                    break
                continue

            report = _join_continuation(report, continuation)
            tail_chars = 4000
        except Exception as e:
            lower = str(e).lower()
            if any(t in lower for t in ["400", "too long", "max", "context"]):
                tail_chars = max(2000, int(tail_chars * 0.6))
                continue
            break

    return report.replace(end_marker, "").rstrip() if end_marker else report


def _score_paragraph(paragraph: str, index: int) -> int:
    """Score paragraph importance for synthesis input trimming."""
    score = 0
    if "[src:" in paragraph:
        score += 3
    if re.search(r"\b\d{4}\b|\b\d+\.\d+|```|\bdef\s+\w+|\bclass\s+\w+|#\s+\w", paragraph):
        score += 2
    if index < 2:
        score += 1
    # Deprioritize transitional fluff
    if re.search(r"^(综上所述|总之|总而言之|最后|综上所述).*", paragraph.strip()):
        score -= 1
    return score


def _deduplicate_consecutive_headings(report: str) -> str:
    """Remove consecutive duplicate markdown headings from the report.

    LLMs occasionally emit the same section heading twice (e.g.
    '## Conclusions\n\n## Conclusions'). This strips the duplicate
    while preserving the first occurrence.
    """
    lines = report.split("\n")
    result: list[str] = []
    prev_heading: str | None = None
    for line in lines:
        m = re.match(r"^(#+ .+)$", line)
        if m:
            current = m.group(1).strip()
            if current == prev_heading:
                continue
            prev_heading = current
        result.append(line)
    return "\n".join(result)


def _trim_reports_by_whole(reports: list[str], max_chars: int) -> str:
    """Trim reports by preserving high-importance paragraphs from each report.

    Strategy: keep all reports, but within each report drop low-value paragraphs
    (transitions, background filler) before removing paragraphs with citations
    or data. Only as a last resort do we drop entire reports.
    """
    if not reports:
        return ""
    separator = "\n\n---\n\n"

    # Phase 1: try including all reports raw
    combined = separator.join(reports)
    if len(combined) <= max_chars:
        return combined

    # Phase 2: compress each report by dropping low-importance paragraphs
    # Budget allocation: proportional to original report length, with a minimum floor
    # so short but critical reports are not squeezed to nothing.
    total_raw = sum(len(r) for r in reports)
    min_budget = min(4000, max_chars // len(reports))
    compressed: list[str] = []
    for report in reports:
        paragraphs = [p for p in report.split("\n\n") if p.strip()]
        if not paragraphs:
            compressed.append("")
            continue
        scored = [(i, p, _score_paragraph(p, i)) for i, p in enumerate(paragraphs)]
        scored.sort(key=lambda x: x[2], reverse=True)
        # Proportional budget for this report
        ratio = len(report) / total_raw if total_raw > 0 else 1 / len(reports)
        report_budget = max(int(max_chars * ratio), min_budget)
        # Greedy rebuild: add paragraphs in importance order until near budget
        kept: list[tuple[int, str]] = []
        current_len = 0
        for idx, para, _ in scored:
            para_len = len(para) + 2  # +2 for \n\n
            if current_len + para_len <= report_budget:
                kept.append((idx, para))
                current_len += para_len
        # Restore original order
        kept.sort(key=lambda x: x[0])
        compressed.append("\n\n".join(p for _, p in kept))

    combined = separator.join(r for r in compressed if r)
    if len(combined) <= max_chars:
        return combined

    # Phase 3: drop shortest compressed reports until we fit
    indexed = sorted(enumerate(compressed), key=lambda x: len(x[1]) if x[1] else 0)
    dropped: set[int] = set()
    for idx, _ in indexed:
        remaining = [compressed[i] for i in range(len(compressed)) if i not in dropped and compressed[i]]
        if not remaining:
            break
        combined = separator.join(remaining)
        if len(combined) <= max_chars:
            return combined
        dropped.add(idx)

    # Fallback: keep at least the longest remaining report
    remaining = [compressed[i] for i in range(len(compressed)) if i not in dropped and compressed[i]]
    if remaining:
        longest = max(remaining, key=len)
        return longest[:max_chars]
    return reports[0][:max_chars] if reports else ""


async def _verify_task_compliance(
    report: str,
    requirements: dict[str, Any],
    user_query: str,
    reports: list[str],
    output_language: str,
) -> str:
    """Add one cited section if the report leaves a user requirement unanswered."""
    requirements_text = format_requirements(requirements)
    if not requirements_text:
        return report

    evidence = select_passages("\n\n".join(reports), f"{user_query} {requirements_text}", 20000)
    try:
        response = await chat(
            role="coordinator",
            messages=[
                {"role": "system", "content": COMPLIANCE_CHECK},
                {"role": "user", "content": (
                    f"User query: {user_query}\n\nRequirements:\n{requirements_text}\n\n"
                    f"Output language: {output_language}\n\n"
                    f"Report:\n{report[:80000]}\n\nEvidence:\n{evidence}"
                )},
            ],
            temperature=0.2,
            max_tokens=4000,
        )
    except Exception as e:
        logger.warning("Task compliance verification failed: %s", e)
        return report

    response = response.strip()
    if not response.startswith("## ") or response.upper().startswith("COMPLIANT"):
        logger.info("Task compliance check added nothing")
        return report
    # A long addition with no source would be the model filling the gap from memory.
    if "[src:" not in response and len(response) > 600:
        logger.warning("Discarded an uncited compliance section (%d chars)", len(response))
        return report
    return f"{report.rstrip()}\n\n{response}\n"


async def synthesize_report(
    user_query: str,
    research_plan: str,
    reports: list[str],
    output_language: str = "English",
    cancel_event=None,
    on_progress=None,
    requirements: dict[str, Any] | None = None,
    depth_profile: DepthProfile | None = None,
) -> str:
    """Write the final report from the subtask reports.

    1. One synthesis call, continued if the output is cut off.
    2. Expansion of the thinnest sections (depth 2-3).
    3. A check that every user requirement is answered (depth 2-3).
    Falls back to concatenating the subtask reports if synthesis fails.
    """
    if depth_profile is None:
        depth_profile = get_depth_profile(2)

    valid_reports = [r for r in reports if r and len(r.strip()) > 100]
    if not valid_reports:
        raise RuntimeError("No subtask produced a report, so there is nothing to write from.")

    try:
        plan = json.loads(research_plan)
    except (json.JSONDecodeError, TypeError):
        plan = {}
    methodology = plan.get("methodology", "")
    structure = plan.get("output_structure") or []
    outline = "\n".join(f"- {h}" for h in structure) if isinstance(structure, list) else structure

    max_input_chars = depth_profile.max_input_chars
    final_report = ""
    for attempt in range(3):
        report_input = _trim_reports_by_whole(valid_reports, max_input_chars)
        try:
            result = await chat(
                role="coordinator",
                messages=[
                    {"role": "system", "content": SYNTHESIS},
                    {"role": "user", "content": (
                        f"User query: {user_query}\n\n"
                        f"User requirements:\n{format_requirements(requirements)}\n\n"
                        f"Output language: {output_language}\n\n"
                        f"Expected structure:\n{outline}\n\n"
                        f"Research approach: {methodology}\n\n"
                        f"Sub-agent reports:\n{report_input}"
                    )},
                ],
                max_tokens=30000,
            )
        except Exception as e:
            logger.warning("Synthesis attempt %d failed: %s", attempt + 1, e)
            if any(t in str(e).lower() for t in ("too long", "context", "token")):
                max_input_chars = int(max_input_chars * 0.6)
            continue

        result = strip_llm_artifacts(result)
        result = await _continue_if_truncated(
            result, user_query, end_marker=_END_MARKER,
            max_rounds=depth_profile.continuation_max_rounds,
            cancel_event=cancel_event,
        )
        result = _deduplicate_consecutive_headings(result.replace(_END_MARKER, "").strip())
        if len(result) > 1000:
            final_report = result
            break
        logger.warning("Synthesis attempt %d too short (%d chars)", attempt + 1, len(result))

    if not final_report:
        logger.warning("All synthesis attempts failed, falling back to concatenation")
        # Demote each report's headings so they nest under a single title
        body = "\n\n".join(re.sub(r"^#", "##", r, flags=re.MULTILINE) for r in valid_reports)
        return f"# {user_query}\n\n{body}\n"

    if depth_profile.deepen_thin_sections:
        final_report = await _deepen_thin_sections(
            final_report,
            valid_reports,
            user_query,
            output_language=output_language,
            cancel_event=cancel_event,
            on_progress=on_progress,
            depth_profile=depth_profile,
        )

    if requirements and depth_profile.verify_compliance:
        final_report = await _verify_task_compliance(
            final_report, requirements, user_query, valid_reports, output_language,
        )

    return final_report


async def _deepen_thin_sections(
    report: str,
    reports: list[str],
    user_query: str,
    output_language: str = "English",
    cancel_event=None,
    on_progress=None,
    depth_profile: DepthProfile | None = None,
) -> str:
    """Expand the weakest ``##`` sections with more evidence, each at most once.

    A section is thin if it is short or has few citations. Summary and conclusion
    sections are left alone.
    """
    if depth_profile is None:
        depth_profile = get_depth_profile(2)

    # parts = [preamble, heading, body, heading, body, ...]
    parts = re.split(r"^(## [^#\n].*)$", report, flags=re.MULTILINE)
    thin: list[tuple[int, int, int]] = []  # (citations, chars, index of heading)
    for i in range(1, len(parts), 2):
        body = parts[i + 1].strip()
        if not body or _SUMMARY_HEADING_RE.search(parts[i]):
            continue
        citations = len(_SRC_RE.findall(body))
        if (
            len(body) < depth_profile.deepen_char_threshold
            or citations < depth_profile.deepen_citation_threshold
        ):
            thin.append((citations, len(body), i))
    thin = sorted(thin)[:depth_profile.deepen_max_sections]
    if not thin:
        return report

    logger.info("Deepening %d thin sections", len(thin))
    evidence_pool = "\n\n".join(reports)
    slots = asyncio.Semaphore(depth_profile.deepen_concurrency)
    done = 0

    async def _expand(i: int) -> None:
        nonlocal done
        heading, body = parts[i].strip(), parts[i + 1].strip()
        async with slots:
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Research cancelled during synthesis deepening")
            expanded = await chat(
                role="coordinator",
                messages=[{
                    "role": "system",
                    "content": DEEPEN_SECTION.format(
                        user_query=user_query,
                        section_title=heading,
                        current_length=len(body),
                        current_content=body,
                        relevant_evidence=select_passages(
                            evidence_pool, f"{heading} {body}", 12000,
                        ),
                        output_language=output_language,
                    ),
                }],
                max_tokens=8000,
            )
        expanded = expanded.replace(_END_MARKER, "").strip()
        # Drop a repeated section heading and demote any other top-level ones
        expanded = re.sub(r"^#{1,3} .*\n", "", expanded, count=1) if (
            expanded.split("\n", 1)[0].lstrip("# ").strip() == heading.lstrip("# ").strip()
        ) else expanded
        expanded = re.sub(r"^#{1,2} ", "### ", expanded, flags=re.MULTILINE).strip()
        if len(expanded) > len(body) * 1.3:
            parts[i + 1] = f"\n\n{expanded}\n\n"
        done += 1
        if on_progress:
            await on_progress(done, len(thin))

    outcomes = await asyncio.gather(*(_expand(i) for _, _, i in thin), return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, asyncio.CancelledError):
            raise outcome
        if isinstance(outcome, BaseException):
            logger.warning("Deepening a section failed: %s", outcome)

    return _deduplicate_consecutive_headings("".join(parts))


def _domain_from_url(url: str) -> str:
    """Extract a short domain label or file name from a URL for use as fallback title."""
    if url.startswith("file://"):
        name = Path(url).name
        return name or "Local Document"
    try:
        domain = urlparse(url).netloc.replace("www.", "")
        return domain or url[:60]
    except Exception:
        return url[:60]


# Patterns to strip existing reference/source sections added by LLMs
_REF_SECTION_PATTERNS = [
    r'\n##+\s*References\s*\n.*?(?=\n##|\Z)',
    r'\n##+\s*Sources\s*\n.*?(?=\n##|\Z)',
    r'\n##+\s*Bibliography\s*\n.*?(?=\n##|\Z)',
    r'\n##+\s*参考文献\s*\n.*?(?=\n##|\Z)',
]


def _strip_existing_ref_sections(report: str) -> str:
    """Remove any LLM-generated References/Sources sections to avoid duplication."""
    original = report
    for pattern in _REF_SECTION_PATTERNS:
        report = re.sub(pattern, '\n', report, flags=re.DOTALL)
    # Guard: for reports >200 chars, if stripping removed >50% of content,
    # the model may have placed a reference heading mid-report.
    if len(original) > 200 and len(report) < len(original) * 0.5:
        logger.warning("_strip_existing_ref_sections removed >50%% of report (%d -> %d chars); skipping strip",
                     len(original), len(report))
        return original.rstrip()
    return report.rstrip()


def _marker_urls(marker_body: str) -> list[str]:
    """URLs in one [src: ...] marker. Models list several in one, or leave out the https://."""
    parts = [re.sub(r"^src:\s*", "", p) for p in _URL_SPLIT_RE.split(marker_body.strip())]
    return [clean_url(f"https://{p}" if _BARE_URL_RE.match(p) else p) for p in parts if p]


def add_citations(
    report: str, sources: list[dict[str, Any]],
    bench_format: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Rule-based citation: number the [src: <url>] markers and generate References.

    Only URLs the research actually returned are allowed. A marker with any other
    URL was made up or garbled by the model and is removed. A source cited more
    than once in a paragraph keeps its last marker only.

    Args:
        bench_format: If True, use `[n]` instead of `[^n]` for compatibility with
            DeepResearch-Bench FACT evaluation (which expects `[15]` style citations).

    Returns (cited_report, stats) where stats counts cited sources, how many of those
    were opened in full, and the unknown URLs that were removed.
    """
    report = re.sub(r"\[[a-z0-9]+_[a-z0-9_]+\]\s*", "", report)
    report = _strip_existing_ref_sections(report)
    known = {canonical_url(s["url"]): s for s in sources if s.get("url")}
    numbers: dict[str, int] = {}
    unknown: set[str] = set()

    def _cite_paragraph(paragraph: str) -> str:
        keys_per_marker: list[list[str]] = []
        for match in _SRC_RE.finditer(paragraph):
            keys = []
            for url in _marker_urls(match.group(1)):
                key = canonical_url(url)
                if key in known:
                    keys.append(key)
                    numbers.setdefault(key, len(numbers) + 1)
                else:
                    unknown.add(url)
            keys_per_marker.append(keys)
        remaining = [k for keys in keys_per_marker for k in keys]

        def _replace(_match: re.Match[str]) -> str:
            out = ""
            for key in keys_per_marker.pop(0):
                remaining.remove(key)
                if key not in remaining:
                    out += f"[{numbers[key]}]" if bench_format else f"[^{numbers[key]}]"
            return out

        cited = _SRC_RE.sub(_replace, paragraph)
        # Close the gap a removed marker leaves before punctuation
        return re.sub(r"(?<=\S) +(?=[.,;:。，；：](?:\s|$))", "", cited)

    # Table rows and list items stand on their own, so each line counts as a paragraph there.
    cited_report = "\n".join(_cite_paragraph(line) for line in report.split("\n"))
    if unknown:
        logger.warning("Removed citations to %d unknown URLs: %s", len(unknown), sorted(unknown)[:5])

    stats = {
        "cited": len(numbers),
        "opened": sum(bool(known[k].get("opened")) for k in numbers),
        "removed_unknown": sorted(unknown),
    }
    if not numbers:
        logger.info("No usable [src: url] markers found; append source list")
        return _append_source_list(cited_report, sources), stats

    lines = []
    for key, number in numbers.items():
        source = known[key]
        url = source["url"]
        title = (source.get("title") or _domain_from_url(url)).replace("[", "(").replace("]", ")")
        is_document = url.startswith(("file://", "doc://"))
        entry = f"{number}. 📄 {title}" if is_document else f"{number}. [{title}]({url})"
        if not bench_format and not source.get("opened"):
            entry += " *(search preview only, page not read)*"
        lines.append(entry)
    return cited_report + "\n\n## References\n\n" + "\n\n".join(lines) + "\n", stats


def _append_source_list(report: str, sources: list[dict[str, Any]]) -> str:
    if not sources:
        return report
    seen_urls: set[str] = set()
    doc_sources: list[tuple[str, str]] = []
    web_sources: list[tuple[str, str]] = []
    for s in sources:
        url = str(s.get("url", "")).strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        title = s.get("title", "Source") or _domain_from_url(url)
        if url.startswith(("file://", "doc://")):
            doc_sources.append((title, url))
        else:
            web_sources.append((title, url))

    refs = ""
    if doc_sources:
        refs += "\n\n## Document Library Sources\n\n"
        for idx, (title, url) in enumerate(doc_sources, start=1):
            refs += f"{idx}. [{title}]({url})\n"
    if web_sources:
        refs += "\n\n## Web Sources\n\n"
        offset = len(doc_sources) + 1
        for idx, (title, url) in enumerate(web_sources, start=offset):
            refs += f"{idx}. [{title}]({url})\n"
    return report + refs
