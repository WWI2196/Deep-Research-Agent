"""Evidence gathered by one subagent, held outside the model's context.

Search results and page text are stored here by URL. The model only ever sees
short observations and refers to sources by URL, while the report writer gets
the passages most relevant to the subtask. This keeps full text out of the
agent transcript without throwing it away.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .helpers import canonical_url, tokenize_terms

_PASSAGE_CHARS = 900
_GAP = "\n[…]\n"


@dataclass
class Source:
    url: str
    title: str
    snippet: str
    kind: str = "searxng"  # "searxng" or "document"
    doc_id: str = ""
    text: str = ""
    quality: float | None = None
    full_text_wanted: bool = False
    search_rank: int = 0
    chunks: list[str] = field(default_factory=list)

    @property
    def opened(self) -> bool:
        """True when real page or document text was read, not just a search snippet."""
        return bool(self.text or self.chunks)

    @property
    def body(self) -> str:
        return self.text or "\n\n".join(self.chunks) or self.snippet

    @property
    def score(self) -> float:
        base = 0.5 if self.quality is None else self.quality
        return max(base, 0.85) if self.kind == "document" else base


def split_passages(text: str, size: int = _PASSAGE_CHARS) -> list[str]:
    """Group consecutive lines into passages of roughly ``size`` characters."""
    passages: list[str] = []
    current = ""
    for line in filter(None, (part.strip() for part in text.split("\n"))):
        while len(line) > size * 2:
            passages.extend(filter(None, [current]))
            current = ""
            cut = line.rfind(" ", size // 2, size)
            cut = cut if cut > 0 else size
            passages.append(line[:cut])
            line = line[cut:].strip()
        if current and len(current) + len(line) > size:
            passages.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        passages.append(current)
    return passages


def select_passages(text: str, query: str, max_chars: int) -> str:
    """Return the passages of ``text`` most relevant to ``query``, in original order.

    Ranking is BM25 over the passages of this one text. The opening passage is
    always kept because it usually states what the page is and when it was written.
    """
    if len(text) <= max_chars:
        return text
    passages = split_passages(text)
    terms = [tokenize_terms(p) for p in passages]
    doc_freq = Counter(t for ts in terms for t in set(ts))
    avg_len = sum(map(len, terms)) / len(terms) or 1.0
    query_terms = set(tokenize_terms(query))

    def bm25(index: int) -> float:
        counts = Counter(terms[index])
        norm = 1.5 * (0.25 + 0.75 * len(terms[index]) / avg_len)
        return sum(
            math.log(1 + (len(passages) - doc_freq[t] + 0.5) / (doc_freq[t] + 0.5))
            * counts[t] * 2.5 / (counts[t] + norm)
            for t in query_terms if counts[t]
        )

    ranked = sorted(range(1, len(passages)), key=bm25, reverse=True)
    kept, used = [0], len(passages[0])
    for index in ranked:
        cost = len(passages[index]) + len(_GAP)
        if used + cost <= max_chars:
            kept.append(index)
            used += cost
    kept.sort()

    out = passages[kept[0]]
    for previous, index in zip(kept, kept[1:]):
        out += ("\n" if index == previous + 1 else _GAP) + passages[index]
    return out[:max_chars]


def _neutralise(text: str) -> str:
    """Stop page text from closing or forging the delimiters that mark it as data."""
    return re.sub(r"<(/?)\s*(source|untrusted)", r"‹\1\2", text, flags=re.IGNORECASE)


class EvidenceStore:
    def __init__(self) -> None:
        self._sources: dict[str, Source] = {}

    def __len__(self) -> int:
        return len(self._sources)

    def get(self, url: str) -> Source | None:
        return self._sources.get(canonical_url(url))

    def all(self) -> list[Source]:
        return list(self._sources.values())

    def add_results(self, results: list[dict[str, Any]]) -> list[Source]:
        """Record search hits. Returns only the sources not seen before."""
        fresh: list[Source] = []
        for rank, item in enumerate(results):
            url = item.get("url", "")
            if not url:
                continue
            key = canonical_url(url)
            source = self._sources.get(key)
            if source is None:
                source = Source(
                    url=url,
                    title=item.get("title", ""),
                    snippet=item.get("description", ""),
                    kind=item.get("source") or "searxng",
                    doc_id=item.get("doc_id", ""),
                    search_rank=rank,
                )
                self._sources[key] = source
                fresh.append(source)
            if source.kind == "document":
                chunk = item.get("description", "")
                if chunk and chunk not in source.chunks:
                    source.chunks.append(chunk)
        return fresh

    def add_fulltext(self, url: str, text: str) -> None:
        source = self.get(url)
        if source is None:
            source = Source(url=url, title="", snippet="")
            self._sources[canonical_url(url)] = source
        source.text = text

    def render(self, query: str, max_chars: int) -> str:
        """Build the writer's evidence block, spending most of the budget on opened sources."""
        ranked = sorted(self.all(), key=lambda s: (s.opened, s.score), reverse=True)
        if not ranked:
            return ""
        opened = sum(s.opened for s in ranked)
        snippets_budget = min(max_chars // 5, 400 * (len(ranked) - opened))
        per_opened = (max_chars - snippets_budget) // max(opened, 1)

        blocks: list[str] = []
        used = 0
        for source in ranked:
            limit = per_opened if source.opened else 400
            body = select_passages(source.body, query, limit)
            status = "full-text" if source.opened else "search-snippet"
            title = source.title.replace('"', "'")
            block = (
                f'<source url="{source.url}" title="{_neutralise(title)}" status="{status}">\n'
                f"{_neutralise(body)}\n</source>"
            )
            if blocks and used + len(block) > max_chars * 1.1:
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)

    def to_sources(self) -> list[dict[str, Any]]:
        """Export for the pipeline state, citations and persistence."""
        return [
            {
                "url": s.url,
                "title": s.title,
                "description": s.snippet[:500],
                "quality_score": s.score,
                "source": s.kind,
                "doc_id": s.doc_id,
                "opened": s.opened,
            }
            for s in self.all()
        ]
