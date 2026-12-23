import asyncio

import numpy as np
import pytest

from src.backend.document_store import DocumentStore, _heading_paths


class HashEmbedding:
    """Deterministic vectors without downloading a model."""

    def encode(self, texts):
        return np.array([[len(t) % 97 + 1.0, sum(map(ord, t)) % 101 + 1.0] for t in texts])


@pytest.fixture
async def library(tmp_path):
    store = DocumentStore(tmp_path / "library")
    store._embedding_model = HashEmbedding()
    collection = await store.create_collection("Reports")
    return store, collection["id"]


async def add(store, collection_id, path, **kwargs):
    await store.add_document(collection_id, path, **kwargs)
    await asyncio.gather(*store._pending_tasks)


def test_heading_paths_follow_the_document():
    text = "# Acme\nintro\n## 2023\nsales up\n## 2024\nsales down\n# Annex\nend"
    chunks = ["intro", "sales up", "sales down", "end"]
    assert _heading_paths(text, chunks) == ["Acme", "Acme > 2023", "Acme > 2024", "Annex"]


async def test_chunk_is_found_by_its_heading(library, tmp_path):
    store, cid = library
    filler = "\n\n".join(
        f"## Section {i}\n\n{'Ordinary text about daily operations. ' * 20}" for i in range(30)
    )
    path = tmp_path / "report.md"
    path.write_text(f"# Annual report\n\n{filler}\n\n## Zanzibar\n\n{'Revenue grew by 3%. ' * 30}")
    await add(store, cid, path)

    hits = await store.query([cid], "Zanzibar", top_k=5)
    match = next(h for h in hits if "Revenue grew" in h["text"])
    assert match["doc_name"] == "report.md" and match["file_path"]
    assert not match["text"].startswith("report.md")


async def test_category_filter_applies_to_keyword_hits(library, tmp_path):
    store, cid = library
    for name, category in (("a.txt", "keep"), ("b.txt", "drop")):
        path = tmp_path / name
        path.write_text("Zebra population report. " * 20)
        await add(store, cid, path, category=category)
    hits = await store.query([cid], "zebra", category_filter="keep")
    assert {h["doc_name"] for h in hits} == {"a.txt"}
