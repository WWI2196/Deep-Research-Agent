"""Research tools for the ReAct agents.

Design principle: the LLM decides WHAT to do; code decides HOW to do it. Tools
read and write the subagent's EvidenceStore, so the model passes URLs and
queries around instead of retyping search results or page text.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from . import search as search_mod
from .config import get_config
from .evidence import EvidenceStore, Source, select_passages
from .helpers import (
    canonical_url,
    enforce_source_diversity,
    enforce_source_type_quota,
    extract_json,
    filter_search_results,
    generate_broader_queries,
    normalize_search_item,
)
from .llm import chat
from .models import DepthProfile, get_depth_profile
from .prompts import SOURCE_EVALUATE, SUBAGENT_REPORT
from .search import RunCache
from .tracing import trace

logger = logging.getLogger(__name__)

SEARCH_TOOLS = ("searxng_search", "document_hybrid_search")

_MAX_QUERIES_PER_CALL = 4
_EVALUATE_BATCH = 20
_OBSERVED_RESULTS = 12
_PREVIEW_CHARS = 1500


class Tool:
    """Lightweight tool wrapper for ReAct Agent."""

    def __init__(
        self,
        name: str,
        description: str,
        params_schema: dict[str, str],
        fn: Callable[..., Awaitable[dict[str, Any]]],
    ):
        self.name = name
        self.description = description
        self.params_schema = params_schema
        self.fn = fn

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        try:
            result = await self.fn(**kwargs)
            return {"success": True, "result": result, "error": None}
        except Exception as exc:
            logger.warning("Tool %s failed: %s", self.name, exc)
            return {"success": False, "result": None, "error": str(exc)}


# ── web search ────────────────────────────────────────────────────

async def _search_one(
    query: str, limit: int, cache: RunCache, broaden: bool,
) -> list[dict[str, Any]]:
    """Search one query, filter the hits, and broaden the query if nothing is left."""

    async def _filtered(q: str) -> list[dict[str, Any]]:
        async def _fetch() -> list[dict[str, Any]]:
            raw = await search_mod.search(q, limit=limit)
            items = (normalize_search_item(i, "searxng") for i in raw.get("data", []))
            return filter_search_results([i for i in items if i], q)

        return await cache.get(("search", q.lower().strip(), limit), _fetch)

    results = await _filtered(query)
    if results or not broaden:
        return results
    for broader in generate_broader_queries(query):
        results = await _filtered(broader)
        if results:
            logger.info("Broadened empty query to '%s' (%d results)", broader, len(results))
            return results
    return []


async def web_search(
    queries: list[str],
    limit: int = 8,
    cache: RunCache | None = None,
    depth_profile: DepthProfile | None = None,
) -> list[dict[str, Any]]:
    """Run several queries at once and merge the hits, best-ranked first, by URL."""
    cache = cache or RunCache()
    profile = depth_profile or get_depth_profile(2)
    batches = await asyncio.gather(
        *(_search_one(q, limit, cache, profile.empty_result_rollback) for q in queries)
    )
    merged: dict[str, dict[str, Any]] = {}
    for rank in range(max((len(b) for b in batches), default=0)):
        for batch in batches:
            if rank < len(batch):
                merged.setdefault(canonical_url(batch[rank]["url"]), batch[rank])
    await trace("subagents", "tool_call_end", f"searxng_search complete ({len(merged)} results)", {
        "queries": queries, "results": len(merged),
    }, level="debug")
    return list(merged.values())


def _as_query_list(query: Any, queries: Any) -> list[str]:
    """Accept ``query`` or ``queries``, as a string or a list, since models vary."""
    raw: list[Any] = []
    for value in (queries, query):
        raw.extend(value if isinstance(value, list) else [value])
    cleaned = [str(q).strip() for q in raw if q and str(q).strip()]
    if not cleaned:
        raise ValueError("Give at least one search query.")
    return list(dict.fromkeys(cleaned))[:_MAX_QUERIES_PER_CALL]


def _list_results(results: list[dict[str, Any]]) -> str:
    lines = [f"Found {len(results)} results:"]
    for i, r in enumerate(results[:_OBSERVED_RESULTS], 1):
        snippet = (r.get("description") or "")[:200]
        lines.append(f"{i}. {r.get('title', '')}\n   URL: {r.get('url', '')}\n   {snippet}")
    return "\n".join(lines)


def _untrusted(text: str) -> str:
    return f"<untrusted_web_content>\n{text}\n</untrusted_web_content>"


# ── document library search ───────────────────────────────────────

async def document_hybrid_search_tool(
    query: str,
    collection_ids: list[str],
    top_k: int = 6,
) -> dict[str, Any]:
    """Search private document collections using hybrid retrieval (vector + BM25 + RRF)."""
    from .document_store import get_document_store

    store = get_document_store()
    results = await store.query(collection_ids, query, top_k=top_k)

    items: list[dict[str, Any]] = []
    for r in results:
        fp = r.get("file_path", "")
        items.append({
            "title": r["doc_name"],
            "url": f"file://{fp}" if fp else f"doc://{r['doc_id']}",
            "description": r["text"][:2000],
            "score": r["score"],
            "source": "document",
            "doc_id": r.get("doc_id", ""),
        })

    await trace(
        "subagents", "tool_call_end",
        f"document_hybrid_search complete ({len(items)} results)",
        {"query": query, "results": len(items)}, level="debug",
    )
    return {"query": query, "results": items, "source": "document"}


# ── source evaluation ─────────────────────────────────────────────

async def _score_batch(batch: list[Source], objective: str) -> None:
    listing = "\n\n".join(
        f"ID: {i}\nURL: {s.url}\nTitle: {s.title}\nSnippet: {s.snippet[:300]}"
        for i, s in enumerate(batch)
    )
    response = await chat(
        role="evaluator",
        messages=[
            {"role": "system", "content": SOURCE_EVALUATE},
            {"role": "user", "content": (
                f"Research objective: {objective}\n\n{_untrusted(listing)}"
            )},
        ],
        temperature=0.1,
    )
    payload = json.loads(extract_json(response))
    for item in payload.get("evaluations", []):
        try:
            source = batch[int(item["id"])]
            source.quality = max(0.0, min(1.0, float(item["normalized_score"])))
            source.full_text_wanted = bool(item.get("full_text"))
        except (KeyError, IndexError, TypeError, ValueError):
            continue


async def evaluate_sources(store: EvidenceStore, objective: str, top_k: int) -> dict[str, Any]:
    """Score every source not scored yet and recommend which to open."""
    pending = [s for s in store.all() if s.quality is None and s.kind != "document"]
    batches = [pending[i:i + _EVALUATE_BATCH] for i in range(0, len(pending), _EVALUATE_BATCH)]
    outcomes = await asyncio.gather(
        *(_score_batch(b, objective) for b in batches), return_exceptions=True,
    )
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            logger.warning("Source evaluation failed: %s", outcome)

    cfg = get_config()
    ranked = [
        {
            "url": s.url, "title": s.title, "quality_score": s.score,
            "full_text": s.full_text_wanted, "source": s.kind,
        }
        for s in store.all() if not s.opened
    ]
    ranked.sort(key=lambda r: r["quality_score"], reverse=True)
    ranked = enforce_source_diversity(ranked, max_per_domain=cfg.max_sources_per_domain)
    ranked = enforce_source_type_quota(ranked, cfg.source_type_quotas, cfg.min_source_per_type)
    wanted = [r for r in ranked if r["full_text"]]
    if len(wanted) < 3:
        wanted += [r for r in ranked if r not in wanted][:3 - len(wanted)]
    selected = [r["url"] for r in wanted[:top_k]]

    lines = [f"Scored {len(pending)} new sources. Open these with fetch_fulltext:"]
    lines += [f"- {r['quality_score']:.2f} {r['title']}: {r['url']}" for r in wanted[:top_k]]
    return {
        "selected_for_fulltext": selected,
        "observation": "\n".join(lines) if selected else "No unopened sources left to evaluate.",
    }


# ── full text ─────────────────────────────────────────────────────

async def fetch_fulltext(
    urls: list[str], store: EvidenceStore, objective: str, cache: RunCache, top_k: int,
) -> dict[str, Any]:
    """Open pages in parallel, keep their full text, and return the relevant passages."""
    urls = [urls] if isinstance(urls, str) else urls
    targets = [
        u for u in dict.fromkeys(urls)
        if u.startswith(("http://", "https://")) and not ((s := store.get(u)) and s.opened)
    ][:top_k]
    if not targets:
        return {"observation": "Those sources are already open. Use them or pick others."}

    texts = await asyncio.gather(
        *(
            cache.get(("page", canonical_url(u)), lambda u=u: search_mod.extract_async(u))
            for u in targets
        ),
        return_exceptions=True,
    )
    shown: list[str] = []
    failed: list[str] = []
    for url, text in zip(targets, texts):
        if isinstance(text, str) and text.strip():
            store.add_fulltext(url, text)
            shown.append(f"## {url}\n{select_passages(text, objective, _PREVIEW_CHARS)}")
        else:
            failed.append(url)

    await trace(
        "subagents", "tool_call_end",
        f"fetch_fulltext complete ({len(shown)} opened, {len(failed)} failed)",
        {"opened": len(shown), "failed": failed}, level="debug",
    )
    observation = f"Opened {len(shown)} of {len(targets)} pages. Most relevant passages:\n"
    observation += _untrusted("\n\n".join(shown)) if shown else "(none)"
    if failed:
        observation += "\nCould not open: " + ", ".join(failed)
    return {"opened": len(shown), "failed": failed, "observation": observation}


# ── report writing ────────────────────────────────────────────────

async def write_subtask_report(
    store: EvidenceStore,
    subtask: dict[str, Any],
    user_query: str,
    requirements: str,
    output_language: str,
    depth_profile: DepthProfile,
    notes: str = "",
    gap: str = "",
) -> str:
    """Write the subtask report from stored evidence, retrying once if unusable."""
    objective = subtask.get("objective") or subtask.get("title", "")
    if not len(store):
        raise RuntimeError("No evidence was gathered. Search before submitting.")
    evidence = store.render(
        f"{subtask.get('title', '')} {objective} {gap}", depth_profile.evidence_chars,
    )

    request = [
        f"Global query: {user_query}",
        f"User requirements:\n{requirements}" if requirements else "",
        f"Your subtask: {subtask.get('title', '')}",
        f"Description: {subtask.get('description', '')}",
        f"Objective: {objective}",
        f"Out of scope: {subtask.get('boundaries', '')}",
        f"This is a second pass. Make sure to close this gap: {gap}" if gap else "",
        f"Researcher's notes:\n{notes}" if notes else "",
        f"Length: {depth_profile.report_min_words}-{depth_profile.report_max_words} words.",
        f"Write in {output_language}.",
        f"Evidence:\n{evidence}",
    ]
    messages = [
        {"role": "system", "content": SUBAGENT_REPORT},
        {"role": "user", "content": "\n\n".join(filter(None, request))},
    ]
    report = await chat(role="subagent", messages=messages)
    if len(report) < 200 or "[src:" not in report:
        logger.warning("Subtask report unusable (%d chars), retrying once", len(report))
        messages[-1]["content"] += (
            "\n\nYour previous attempt was empty or had no [src: <url>] citations. "
            "Write the full report and cite every factual claim."
        )
        report = await chat(role="subagent", messages=messages)
    if len(report) < 200:
        raise RuntimeError("The model returned no usable report.")
    return report


# ── Tool registry ─────────────────────────────────────────────────

def _search_tool(
    store: EvidenceStore | None, cache: RunCache, profile: DepthProfile,
) -> Tool:
    async def _run(
        query: Any = None, queries: Any = None, limit: int = 8, **_: Any,
    ) -> dict[str, Any]:
        limit = max(1, min(int(limit), 20))
        results = await web_search(_as_query_list(query, queries), limit, cache, profile)
        note = ""
        if store is not None:
            fresh = len(store.add_results(results))
            if results and fresh <= len(results) // 2:
                note = f"\n{len(results) - fresh} of these were found before. Change the angle."
        return {
            "results": results,
            "observation": _untrusted(_list_results(results)) + note,
        }

    return Tool(
        name="searxng_search",
        description=(
            "Search the web. Pass 2-4 differently angled queries at once; they run in "
            "parallel and count as one search round."
        ),
        params_schema={"queries": "list[str]", "limit": "int, results per query, default 8"},
        fn=_run,
    )


def _document_tool(store: EvidenceStore | None, collection_ids: list[str]) -> Tool:
    async def _run(query: Any = None, top_k: int = 6, **_: Any) -> dict[str, Any]:
        found = await document_hybrid_search_tool(
            _as_query_list(query, None)[0], collection_ids, max(1, min(int(top_k), 20)),
        )
        if store is not None:
            store.add_results(found["results"])
        return {**found, "observation": _untrusted(_list_results(found["results"]))}

    return Tool(
        name="document_hybrid_search",
        description="Search the user's own document library. Returns the matching passages.",
        params_schema={"query": "str", "top_k": "int, default 6"},
        fn=_run,
    )


def build_planner_tools(
    cache: RunCache, document_collections: list[str] | None, profile: DepthProfile,
) -> list[Tool]:
    """Search-only tools: the planner explores the topic, it does not write reports."""
    tools = [_search_tool(None, cache, profile)]
    if document_collections:
        tools.append(_document_tool(None, document_collections))
    return tools


def build_research_tools(
    store: EvidenceStore,
    subtask: dict[str, Any],
    user_query: str,
    requirements: str,
    output_language: str,
    cache: RunCache,
    depth_profile: DepthProfile,
    document_collections: list[str] | None = None,
    gap: str = "",
) -> list[Tool]:
    """Build one subagent's tools, bound to its evidence store and subtask."""
    objective = " ".join(
        filter(None, [subtask.get("title"), subtask.get("objective"), gap])
    )
    top_k = depth_profile.fulltext_top_k

    async def _evaluate(**_: Any) -> dict[str, Any]:
        return await evaluate_sources(store, objective, top_k)

    async def _fetch(urls: list[str], **_: Any) -> dict[str, Any]:
        return await fetch_fulltext(urls, store, objective, cache, top_k)

    async def _submit(notes: str = "", **_: Any) -> dict[str, Any]:
        report = await write_subtask_report(
            store, subtask, user_query, requirements, output_language,
            depth_profile, notes=str(notes), gap=gap,
        )
        return {"report": report}

    tools = [_search_tool(store, cache, depth_profile)]
    if document_collections:
        tools.append(_document_tool(store, document_collections))
    if depth_profile.evaluate_sources:
        tools.append(Tool(
            name="evaluate_sources",
            description=(
                "Score every search result so far for relevance and authority, and get the "
                "URLs worth opening."
            ),
            params_schema={},
            fn=_evaluate,
        ))
    tools += [
        Tool(
            name="fetch_fulltext",
            description=(
                f"Open up to {top_k} pages at once and read their most relevant passages. "
                "The full text is kept for the report."
            ),
            params_schema={"urls": "list[str]"},
            fn=_fetch,
        ),
        Tool(
            name="submit_report",
            description=(
                "Finish. A report is written from everything you opened. Put your main "
                "findings, disagreements between sources, and open questions in notes."
            ),
            params_schema={"notes": "str"},
            fn=_submit,
        ),
    ]
    return tools
