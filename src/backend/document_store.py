"""Document store — Chroma vector + bm25s keyword + RRF hybrid retrieval.

All public methods are async; blocking IO runs via asyncio.to_thread.
"""

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any

import bm25s
import chromadb
import jieba

from .config import get_config
from .document_parser import parse_document
from .persistence import (
    delete_collection_db,
    delete_document_db,
    get_collection_db,
    get_document_db,
    list_collections_db,
    list_documents_db,
    persist_collection,
    persist_document,
    update_document_status,
)
from .tracing import trace

logger = logging.getLogger(__name__)

# ── chunking defaults ───────────────────────────────────────────

_CHUNK_SIZE = 800
_CHUNK_OVERLAP = 100
_SEPARATORS = ["\n\n", "\n", ". ", "。", "！", "？", " ", ""]

DB_DIR = Path.home() / ".deep-research"
CHROMA_DIR = DB_DIR / "chroma"
BM25_DIR = DB_DIR / "bm25"
DOCS_DIR = DB_DIR / "docs"


# ── helpers ─────────────────────────────────────────────────────

def _split_text(text: str, chunk_size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP) -> list[str]:
    """Recursive text splitter with semantic separators."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks: list[str] = []
    for sep in _SEPARATORS:
        if sep in text:
            parts = text.split(sep)
            current = ""
            for part in parts:
                candidate = (current + sep + part).strip() if current else part.strip()
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = part.strip()
            if current:
                chunks.append(current)
            break
    else:
        # Hard split by characters
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size].strip()
            if chunk:
                chunks.append(chunk)

    # Recursively split oversized chunks
    result: list[str] = []
    for chunk in chunks:
        if len(chunk) > chunk_size:
            result.extend(_split_text(chunk, chunk_size, overlap))
        else:
            result.append(chunk)
    return result


def _heading_paths(text: str, chunks: list[str]) -> list[str]:
    """For each chunk, the markdown headings it sits under, outermost first."""
    headings = [
        (m.start(), len(m.group(1)), m.group(2).strip())
        for m in re.finditer(r"^(#{1,6})\s+(.+)$", text, flags=re.MULTILINE)
    ]
    paths: list[str] = []
    position = 0
    for chunk in chunks:
        # Chunks appear in order. Match on the start only: splitting trims whitespace.
        found = text.find(chunk[:60], position)
        position = found if found >= 0 else position
        path: dict[int, str] = {}
        for start, level, title in headings:
            if start > position:
                break
            path = {lv: t for lv, t in path.items() if lv < level}
            path[level] = title
        paths.append(" > ".join(path.values()))
    return paths


async def _describe_chunks(text: str, chunks: list[str]) -> list[str]:
    """Ask the LLM for a sentence or two placing each chunk within its document.

    This is the "contextual retrieval" step. The document comes first and is the same
    for every chunk, so providers with prompt caching charge little for repeats. A chunk
    whose call fails is indexed without a description.
    """
    from .llm import chat

    document = text[:100_000]

    async def _describe(chunk: str) -> str:
        try:
            answer = await chat(
                role="evaluator",
                messages=[{"role": "user", "content": (
                    f"<document>\n{document}\n</document>\n\n"
                    f"Here is a chunk from that document:\n<chunk>\n{chunk}\n</chunk>\n\n"
                    "Write one or two sentences placing this chunk within the document, to help "
                    "a search engine find it. Name the subject, and the entity or period it is "
                    "about if the chunk leaves them out. Use the document's language. Reply with "
                    "those sentences only."
                )}],
                temperature=0.0,
            )
            return answer.strip()[:600]
        except Exception as exc:
            logger.warning("Could not describe a chunk: %s", exc)
            return ""

    # The first call fills the prompt cache for the rest
    first = await _describe(chunks[0])
    return [first, *await asyncio.gather(*map(_describe, chunks[1:]))]


async def _chunk_contexts(doc_name: str, text: str, chunks: list[str]) -> list[str]:
    """Context stored with each chunk and indexed in front of it, but not shown as its text."""
    contexts = [
        f"{doc_name} > {path}" if path else doc_name for path in _heading_paths(text, chunks)
    ]
    if get_config().contextual_chunks:
        described = await _describe_chunks(text, chunks)
        contexts = [f"{c}\n{d}" if d else c for c, d in zip(contexts, described)]
    return contexts


def _tokenize_chinese(text: str) -> list[str]:
    return list(jieba.cut(text))


def _rrf_fusion(
    vector_results: list[tuple[str, int]],
    bm25_results: list[tuple[str, int]],
    k: int = 60,
) -> dict[str, float]:
    """Reciprocal Rank Fusion. Inputs: [(chunk_id, rank), ...]. Returns {chunk_id: score}."""
    scores: dict[str, float] = {}
    for chunk_id, rank in vector_results:
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    for chunk_id, rank in bm25_results:
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


class DocumentStore:
    """Manages collections of documents with hybrid (vector + BM25) retrieval."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = base_dir or DB_DIR
        self._chroma_dir = self._base_dir / "chroma"
        self._bm25_dir = self._base_dir / "bm25"
        self._docs_dir = self._base_dir / "docs"

        for d in (self._chroma_dir, self._bm25_dir, self._docs_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._chroma_client = chromadb.PersistentClient(path=str(self._chroma_dir))
        self._embedding_model: Any | None = None
        self._model_lock = asyncio.Lock()
        self._indexing_locks: dict[str, asyncio.Lock] = {}
        self._pending_tasks: set[asyncio.Task] = set()

    # ── indexing lock per collection ────────────────────────────

    def _get_indexing_lock(self, collection_id: str) -> asyncio.Lock:
        if collection_id not in self._indexing_locks:
            self._indexing_locks[collection_id] = asyncio.Lock()
        return self._indexing_locks[collection_id]

    # ── embedding lazy init ─────────────────────────────────────

    async def _get_embedding_model(self) -> Any:
        if self._embedding_model is not None:
            return self._embedding_model
        async with self._model_lock:
            if self._embedding_model is not None:
                return self._embedding_model
            from sentence_transformers import SentenceTransformer
            name = get_config().embedding_model
            self._embedding_model = await asyncio.to_thread(SentenceTransformer, name)
            logger.info("Loaded embedding model: %s", name)
        return self._embedding_model

    # ── collection CRUD ─────────────────────────────────────────

    async def create_collection(self, name: str, description: str = "") -> dict[str, Any]:
        collection_id = str(uuid.uuid4())
        await asyncio.to_thread(
            self._chroma_client.create_collection,
            name=collection_id,
            metadata={"name": name, "description": description},
        )
        await persist_collection(collection_id, name, description)
        logger.info("Created collection %s (%s)", name, collection_id)
        return {"id": collection_id, "name": name, "description": description, "doc_count": 0}

    async def delete_collection(self, collection_id: str) -> bool:
        import shutil

        # All cleanup operations are independent — run in parallel
        bm25_path = self._bm25_dir / collection_id
        doc_dir = self._docs_dir / collection_id

        cleanup_tasks = [
            asyncio.to_thread(self._chroma_client.delete_collection, name=collection_id),
            asyncio.to_thread(shutil.rmtree, bm25_path, ignore_errors=True) if bm25_path.exists() else asyncio.sleep(0),
            asyncio.to_thread(shutil.rmtree, doc_dir, ignore_errors=True) if doc_dir.exists() else asyncio.sleep(0),
            delete_collection_db(collection_id),
        ]
        await asyncio.gather(*cleanup_tasks, return_exceptions=True)
        logger.info("Deleted collection %s", collection_id)
        return True

    async def list_collections(self) -> list[dict[str, Any]]:
        rows = await list_collections_db()
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "description": r.get("description", ""),
                "doc_count": r.get("doc_count", 0),
                "created_at": r.get("created_at", 0),
            }
            for r in rows
        ]

    async def get_collection(self, collection_id: str) -> dict[str, Any] | None:
        row = await get_collection_db(collection_id)
        if not row:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "description": row.get("description", ""),
            "doc_count": row.get("doc_count", 0),
            "created_at": row.get("created_at", 0),
        }

    # ── document CRUD ───────────────────────────────────────────

    async def add_document(
        self,
        collection_id: str,
        file_path: Path,
        name: str | None = None,
        category: str = "",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Stage a document for async indexing. Returns immediately with pending status."""
        doc_id = str(uuid.uuid4())
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        doc_name = name or file_path.name
        tags = tags or []

        # Copy to storage
        dest_dir = self._docs_dir / collection_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{doc_id}{ext}"
        await asyncio.to_thread(
            file_path.read_bytes
        )  # ensure readable
        import shutil
        await asyncio.to_thread(shutil.copy2, file_path, dest_path)

        # Persist as pending
        await persist_document(
            doc_id=doc_id,
            collection_id=collection_id,
            name=doc_name,
            file_path=str(dest_path),
            file_type=ext.lstrip("."),
            category=category,
            tags=json.dumps(tags),
            page_count=0,
            chunk_count=0,
            status="pending",
        )

        # Launch background indexing
        task = asyncio.create_task(
            self._process_document(
                collection_id, doc_id, doc_name, str(dest_path), ext, category, tags,
            ),
            name=f"index-{doc_id}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

        logger.info("Staged document %s (%s) for async indexing", doc_name, doc_id)
        return {
            "id": doc_id,
            "name": doc_name,
            "success": True,
            "status": "pending",
            "chunk_count": 0,
            "error": "",
        }

    async def _process_document(
        self,
        collection_id: str,
        doc_id: str,
        doc_name: str,
        dest_path: str,
        ext: str,
        category: str,
        tags: list[str],
    ) -> None:
        """Background task: parse, chunk, embed, and index a document."""
        async with self._get_indexing_lock(collection_id):
            await update_document_status(doc_id, status="indexing")

            try:
                parse_result = await asyncio.to_thread(parse_document, dest_path)
                if not parse_result["success"]:
                    await update_document_status(
                        doc_id, status="failed", error_msg=parse_result.get("error", "Parse failed")
                    )
                    return

                text = parse_result["text"]
                chunks = _split_text(text)

                if not chunks:
                    await update_document_status(
                        doc_id, status="failed", error_msg="No text chunks generated"
                    )
                    return

                # Embed and add to Chroma
                model = await self._get_embedding_model()
                contexts = await _chunk_contexts(doc_name, text, chunks)
                embeddings = await asyncio.to_thread(
                    model.encode, [f"{ctx}\n{chunk}" for ctx, chunk in zip(contexts, chunks)],
                )

                chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
                metadatas = [
                    {
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "collection_id": collection_id,
                        "category": category,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "source_type": ext.lstrip("."),
                        "file_path": dest_path,
                        "context": contexts[i],
                    }
                    for i in range(len(chunks))
                ]

                collection = self._chroma_client.get_or_create_collection(name=collection_id)
                await asyncio.to_thread(
                    collection.add,
                    ids=chunk_ids,
                    documents=chunks,
                    embeddings=embeddings.tolist(),
                    metadatas=metadatas,
                )

                # Rebuild bm25 index for the whole collection
                await self._rebuild_bm25_index(collection_id)

                # Update status
                await update_document_status(
                    doc_id,
                    status="indexed",
                    chunk_count=len(chunks),
                    page_count=parse_result.get("page_count", 0),
                )

                logger.info(
                    "Indexed document %s in collection %s (%d chunks)",
                    doc_name, collection_id, len(chunks),
                )
            except Exception as exc:
                logger.exception("Failed to index document %s: %s", doc_id, exc)
                await update_document_status(doc_id, status="failed", error_msg=str(exc))

    async def delete_document(self, collection_id: str, doc_id: str) -> bool:
        # Cancel any pending indexing task for this doc (best-effort)
        for task in list(self._pending_tasks):
            if task.get_name() == f"index-{doc_id}":
                task.cancel()

        # Remove from Chroma
        try:
            collection = self._chroma_client.get_collection(name=collection_id)
            all_data = await asyncio.to_thread(collection.get)
            ids_to_remove = [
                cid for cid in all_data.get("ids", [])
                if cid.startswith(f"{doc_id}_chunk_")
            ]
            if ids_to_remove:
                await asyncio.to_thread(collection.delete, ids=ids_to_remove)
        except Exception as exc:
            logger.warning("Chroma delete document %s: %s", doc_id, exc)

        # Delete file
        doc_path = _get_document_file_path(collection_id, doc_id)
        if doc_path and doc_path.exists():
            await asyncio.to_thread(doc_path.unlink, missing_ok=True)

        # Rebuild bm25
        await self._rebuild_bm25_index(collection_id)
        await delete_document_db(collection_id, doc_id)
        logger.info("Deleted document %s from collection %s", doc_id, collection_id)
        return True

    async def list_documents(self, collection_id: str) -> list[dict[str, Any]]:
        rows = await list_documents_db(collection_id)
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "file_type": r.get("file_type", ""),
                "category": r.get("category", ""),
                "tags": json.loads(r["tags"]) if r.get("tags") else [],
                "page_count": r.get("page_count", 0),
                "chunk_count": r.get("chunk_count", 0),
                "status": r.get("status", ""),
                "error_msg": r.get("error_msg", ""),
                "created_at": r.get("created_at", 0),
            }
            for r in rows
        ]

    # ── re-indexing ─────────────────────────────────────────────

    async def reindex_document(self, collection_id: str, doc_id: str) -> dict[str, Any]:
        """Re-parse and re-index a single document."""
        row = await get_document_db(doc_id)
        if not row or row["collection_id"] != collection_id:
            return {"success": False, "error": "Document not found"}

        # Delete existing chunks from Chroma first
        try:
            collection = self._chroma_client.get_collection(name=collection_id)
            all_data = await asyncio.to_thread(collection.get)
            ids_to_remove = [
                cid for cid in all_data.get("ids", [])
                if cid.startswith(f"{doc_id}_chunk_")
            ]
            if ids_to_remove:
                await asyncio.to_thread(collection.delete, ids=ids_to_remove)
        except Exception as exc:
            logger.warning("Chroma cleanup before reindex %s: %s", doc_id, exc)

        # Reset status and re-process
        await update_document_status(doc_id, status="pending", chunk_count=0, error_msg="")
        task = asyncio.create_task(
            self._process_document(
                collection_id=collection_id,
                doc_id=doc_id,
                doc_name=row["name"],
                dest_path=row["file_path"],
                ext=f".{row.get('file_type', '')}" if row.get("file_type") else "",
                category=row.get("category", ""),
                tags=json.loads(row["tags"]) if row.get("tags") else [],
            ),
            name=f"index-{doc_id}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

        return {"success": True, "id": doc_id, "status": "pending"}

    async def reindex_collection(self, collection_id: str) -> dict[str, Any]:
        """Re-index all documents in a collection."""
        docs = await list_documents_db(collection_id)
        if not docs:
            return {"success": True, "reindexed": 0}

        # Clear Chroma collection entirely
        try:
            await asyncio.to_thread(
                self._chroma_client.delete_collection, name=collection_id
            )
            await asyncio.to_thread(
                self._chroma_client.create_collection,
                name=collection_id,
                metadata={"name": collection_id},
            )
        except Exception as exc:
            logger.warning("Chroma reset for reindex %s: %s", collection_id, exc)

        reindexed = 0
        for row in docs:
            doc_id = row["id"]
            await update_document_status(doc_id, status="pending", chunk_count=0, error_msg="")
            task = asyncio.create_task(
                self._process_document(
                    collection_id=collection_id,
                    doc_id=doc_id,
                    doc_name=row["name"],
                    dest_path=row["file_path"],
                    ext=f".{row.get('file_type', '')}" if row.get("file_type") else "",
                    category=row.get("category", ""),
                    tags=json.loads(row["tags"]) if row.get("tags") else [],
                ),
                name=f"index-{doc_id}",
            )
            self._pending_tasks.add(task)
            task.add_done_callback(self._pending_tasks.discard)
            reindexed += 1

        # Remove old bm25 index; will be rebuilt per document
        bm25_path = self._bm25_dir / collection_id
        if bm25_path.exists():
            import shutil
            await asyncio.to_thread(shutil.rmtree, bm25_path, ignore_errors=True)

        logger.info("Reindexing collection %s (%d documents)", collection_id, reindexed)
        return {"success": True, "reindexed": reindexed}

    # ── bm25s index management ──────────────────────────────────

    async def _rebuild_bm25_index(self, collection_id: str) -> None:
        """Rebuild bm25s index from all chunks in a Chroma collection."""
        try:
            collection = self._chroma_client.get_collection(name=collection_id)
        except Exception:
            logger.warning("Collection %s not found for bm25 rebuild", collection_id)
            return

        all_data = await asyncio.to_thread(collection.get)
        ids = all_data.get("ids", [])
        documents = all_data.get("documents", [])

        if not documents:
            # No documents — remove index if exists
            bm25_path = self._bm25_dir / collection_id
            if bm25_path.exists():
                import shutil
                await asyncio.to_thread(shutil.rmtree, bm25_path, ignore_errors=True)
            return

        # Tokenize Chinese
        contexts = [(meta or {}).get("context", "") for meta in all_data["metadatas"]]
        tokenized_corpus = bm25s.tokenize([
            " ".join(_tokenize_chinese(f"{ctx}\n{doc}")) for ctx, doc in zip(contexts, documents)
        ])

        retriever = bm25s.BM25()
        await asyncio.to_thread(retriever.index, tokenized_corpus)

        # Save
        bm25_path = self._bm25_dir / collection_id
        bm25_path.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(retriever.save, str(bm25_path))

        # Save corpus mapping
        corpus_mapping = {
            id_: {"text": doc} for id_, doc in zip(ids, documents)
        }
        corpus_file = bm25_path / "corpus.json"
        await asyncio.to_thread(
            corpus_file.write_text,
            json.dumps(corpus_mapping, ensure_ascii=False),
            encoding="utf-8",
        )

        logger.info("Rebuilt bm25 index for collection %s (%d chunks)", collection_id, len(documents))

    # ── hybrid search ───────────────────────────────────────────

    async def query(
        self,
        collection_ids: list[str],
        query_text: str,
        top_k: int = 10,
        category_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid search across collections. Returns top-k chunks."""
        if not collection_ids:
            return []

        # Search all collections in parallel
        tasks = [
            self._query_single_collection(cid, query_text, top_k, category_filter)
            for cid in collection_ids
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_results: list[dict[str, Any]] = []
        for r in results:
            if isinstance(r, Exception):
                logger.warning("Query collection failed: %s", r)
                continue
            all_results.extend(r)

        # Sort by RRF score descending
        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results[:top_k]

    async def _query_single_collection(
        self, collection_id: str, query_text: str, top_k: int, category_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Vector + BM25 + RRF for a single collection. Vector and BM25 run in parallel."""
        collection = self._chroma_client.get_or_create_collection(name=collection_id)

        # ── vector search (async helper) ──
        async def _vector_search():
            model = await self._get_embedding_model()
            query_embedding = await asyncio.to_thread(model.encode, [query_text])
            vec_kwargs: dict[str, Any] = {
                "query_embeddings": query_embedding.tolist(),
                "n_results": top_k * 2,
                "include": ["documents", "metadatas", "distances"],
            }
            if category_filter:
                vec_kwargs["where"] = {"category": category_filter}
            return await asyncio.to_thread(collection.query, **vec_kwargs)

        # ── bm25 search (async helper) ──
        async def _bm25_search():
            bm25_path = self._bm25_dir / collection_id
            if not bm25_path.exists() or not (bm25_path / "corpus.json").exists():
                return None, {}, []
            try:
                retriever = bm25s.BM25()
                retriever = await asyncio.to_thread(retriever.load, str(bm25_path))
                corpus_file = bm25_path / "corpus.json"
                corpus_raw = await asyncio.to_thread(corpus_file.read_text, encoding="utf-8")
                corpus_map = json.loads(corpus_raw)
                corpus_ids = list(corpus_map.keys())
                query_tokens = bm25s.tokenize(" ".join(_tokenize_chinese(query_text)))
                bm25_k = min(top_k * 2, len(corpus_ids))
                results, scores = await asyncio.to_thread(retriever.retrieve, query_tokens, k=bm25_k)
                bm25_ranking: list[tuple[str, int]] = []
                bm25_text: dict[str, str] = {}
                for rank, (idx, score) in enumerate(zip(results[0], scores[0]), start=1):
                    # A zero score shares no word with the query. Ranking it anyway would
                    # let it outscore a real match once the two lists are fused.
                    if score > 0 and idx < len(corpus_ids):
                        cid = corpus_ids[idx]
                        bm25_ranking.append((cid, rank))
                        bm25_text[cid] = corpus_map[cid].get("text", "")
                return corpus_map, bm25_text, bm25_ranking
            except Exception as exc:
                logger.warning("BM25 search failed for %s: %s", collection_id, exc)
                return None, {}, []

        # Run both searches concurrently
        (vec_result, (_, bm25_text, bm25_ranking)) = await asyncio.gather(
            _vector_search(), _bm25_search(),
        )

        # ── process vector results ──
        vector_ranking: list[tuple[str, int]] = []
        vector_meta: dict[str, dict[str, Any]] = {}
        vector_text: dict[str, str] = {}
        ids_list = vec_result.get("ids", [[]])[0]
        docs_list = vec_result.get("documents", [[]])[0]
        meta_list = vec_result.get("metadatas", [[]])[0]
        for rank, (cid, text, meta) in enumerate(zip(ids_list, docs_list, meta_list), start=1):
            vector_ranking.append((cid, rank))
            vector_meta[cid] = meta
            vector_text[cid] = text

        await trace("subagents", "rag_vector_results", f"Vector search returned {len(vector_ranking)} chunks", {
            "collection_id": collection_id,
            "query": query_text,
            "n_results": top_k * 2,
            "category_filter": category_filter,
            "chunks": [
                {"chunk_id": cid, "rank": rank, "doc_name": vector_meta.get(cid, {}).get("doc_name", ""), "distance": vec_result.get("distances", [[]])[0][i] if vec_result.get("distances") and i < len(vec_result["distances"][0]) else None}
                for i, (cid, rank) in enumerate(vector_ranking[:10])
            ],
        }, level="debug")

        # ── RRF fusion ──
        rrf_scores = _rrf_fusion(vector_ranking, bm25_ranking)
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        await trace("subagents", "rag_rrf_fusion", f"RRF fusion combined {len(vector_ranking)} vector + {len(bm25_ranking)} bm25 into {len(rrf_scores)} unique chunks", {
            "collection_id": collection_id,
            "vector_count": len(vector_ranking),
            "bm25_count": len(bm25_ranking),
            "fusion_count": len(rrf_scores),
            "top_scores": [
                {"chunk_id": cid, "score": round(rrf_scores[cid], 4)}
                for cid in sorted_ids[:10]
            ],
        }, level="debug")

        # Keyword-only hits come without metadata, which holds their document name and path
        missing = [cid for cid in sorted_ids if cid not in vector_meta]
        if missing:
            found = await asyncio.to_thread(collection.get, ids=missing, include=["metadatas"])
            vector_meta.update(zip(found["ids"], found["metadatas"]))
        if category_filter:
            sorted_ids = [
                cid for cid in sorted_ids
                if vector_meta.get(cid, {}).get("category") == category_filter
            ]

        # ── assemble results ──
        output: list[dict[str, Any]] = []
        for cid in sorted_ids[:top_k]:
            meta = vector_meta.get(cid, {})
            text = vector_text.get(cid) or bm25_text.get(cid, "")

            output.append({
                "chunk_id": cid,
                "collection_id": collection_id,
                "doc_id": meta.get("doc_id", ""),
                "doc_name": meta.get("doc_name", ""),
                "text": text,
                "score": rrf_scores[cid],
                "category": meta.get("category", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "total_chunks": meta.get("total_chunks", 0),
                "file_path": meta.get("file_path", ""),
            })

        await trace("subagents", "rag_results", f"Final RAG results: {len(output)} chunks", {
            "collection_id": collection_id,
            "query": query_text,
            "category_filter": category_filter,
            "output_count": len(output),
            "chunks": [
                {"chunk_id": o["chunk_id"], "doc_name": o["doc_name"], "score": round(o["score"], 4), "category": o["category"], "text_preview": o["text"][:200]}
                for o in output[:10]
            ],
        }, level="debug")

        return output


# ── DocumentStore singleton ────────────────────────────────────

_store_singleton: DocumentStore | None = None


def get_document_store() -> DocumentStore:
    """Return a shared DocumentStore singleton (avoids re-creating ChromaClient per call)."""
    global _store_singleton
    if _store_singleton is None:
        _store_singleton = DocumentStore()
    return _store_singleton


def _get_document_file_path(collection_id: str, doc_id: str) -> Path | None:
    """Helper to find document file path on disk."""
    doc_dir = DOCS_DIR / collection_id
    if not doc_dir.exists():
        return None
    for p in doc_dir.iterdir():
        if p.stem == doc_id:
            return p
    return None
