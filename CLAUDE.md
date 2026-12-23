# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development commands

```bash
# Python (uv)
uv sync                                    # install all deps + venv
uv sync --group dev                        # include dev deps (ruff, mypy, pytest)
uv run uvicorn src.backend.server:app --host 127.0.0.1 --port 8787  # start server

# Lint & type check
uv run pytest                              # offline tests: fake model, search and web (tests/fake_services.py)
uv run ruff check src/ tests/              # lint (only E501 line-length findings are expected)
uv run mypy src/ --strict                  # type check (not yet passing)

# SearXNG (required for search)
cd ~/searxng && docker compose up -d       # start search engine
curl "http://127.0.0.1:8080/search?q=test&format=json"  # verify
```

## Architecture

**Product**: Web app (Python FastAPI backend + browser frontend). Users `git clone`, configure `~/.deep-research/config.yaml`, start SearXNG, run the server, open browser. Reference UI: Codex for Mac — dark, minimal, clean typography.

**Directory layout**:
- `src/backend/` — Python research engine (FastAPI + LangGraph + SQLite + Chroma), also serves static frontend files
  - `server.py` — FastAPI app, REST endpoints + SSE streaming. 23 endpoints total (9 research + 12 document + 2 tracing).
  - `config.py` — Configuration loading (env var > config.yaml > built-in default). `PROVIDER_PRESETS` gives each provider's endpoint, key variable and default model; a provider key found in the environment selects that provider. A provider's key is only sent to that provider's own endpoint. `save_config()` preserves unmanaged settings and never copies environment keys into the file.
  - `models.py` — `ResearchState` TypedDict, Pydantic models and `DepthProfile` (limits per depth). LangGraph silently drops state keys that are missing from the TypedDict, so declare every new key.
  - `graph.py` — LangGraph `StateGraph` with **7 async nodes**, `build_and_run_graph()`. Checks SearXNG before the first model call. State maintains `_subtask_report_map: dict[str, str]` for precise deduplication when reflection re-runs subtasks.
  - `llm.py` — Unified async `chat()`: concurrency limit, optional request pacing, retries that honour Retry-After, and learning from 400s (drops parameters a model rejects, lowers the output cap)
  - `usage.py` — `UsageMeter`, carried by a contextvar: calls, tokens and cost per run
  - `evidence.py` — `EvidenceStore`: sources and page text held outside the model's context, with BM25 passage selection for the report writer
  - `react_agent.py` — JSON think/act/observe loop. A terminal tool ends the run. Old observations are cleared in batches.
  - `tools.py` — Tools bound to one subtask's evidence store. Observations are short; full text stays in the store.
  - `helpers.py` — Pure text/JSON/URL utilities (extract_json, canonical_url, tokenize_terms, resolve_output_language, needs_continuation, enforce_source_diversity, filter_search_results, etc.)
  - `planning.py` — Planning-phase agents: `generate_research_plan` (structured JSON), `split_into_subtasks` (self-heal retry), `assign_unique_ids`
  - `subagent.py` — `run_subagent` (one ReAct run with its evidence store) and `run_subagents_parallel` (limited concurrency)
  - `synthesis.py` — `synthesize_report` (single pass + truncation continuation + compliance check on the full report), `_deepen_thin_sections` (skips summary-type sections), `add_citations` (rule-based [src: url] → [^n], removes URLs the research never returned, marks sources that were never opened)
  - `search.py` — SearXNG search (raises `SearchUnavailableError` on an outage) + content extraction: direct download parsed by trafilatura or pdfplumber → Crawl4AI browser pool → Chrome fallback. Non-public addresses are refused, on redirects too (`ALLOW_PRIVATE_URLS=1` lifts this for tests). `RunCache` shares searches and pages between the subagents of a run.
  - `prompts.py` — System prompts. They are static, so providers can cache them; per-run details go in the user message.
  - `persistence.py` — SQLite persistence (runs, checkpoints, sources, subagent_reports, **collections, documents**). Thread-local connection pool with WAL mode + 8MB cache. `close_connections()` for shutdown cleanup. `update_run_status` only sets `completed_at` for terminal states (completed/cancelled/failed).
  - `export.py` — Markdown export
  - `document_store.py` — Chroma + bm25s + RRF hybrid retrieval core. `DocumentStore` class with singleton pattern (`get_document_store()`). Each chunk is indexed behind its document name and heading path, plus an LLM description when `library.contextual_chunks` is on. Keyword hits with a zero score are not ranked.
  - `document_parser.py` — **v3** PDF/DOCX/TXT/MD/HTML unified parsing entry
  - `tracing.py` — **v3** Structured tracing for research runs. `trace()` / `trace_llm_call()` use `contextvars` to propagate `run_id` implicitly through async call stacks. Log levels: debug/info/warning/error, controlled by `AppConfig.log_level`. `trace_llm_call` stores `error` as `None` when absent (not empty string) to avoid false positives in `error IS NOT NULL` queries.
  - `providers/` — `OpenAICompatibleProvider` and `AnthropicProvider` (+ base class with exponential backoff)
- `src/renderer/` — Frontend UI (Vanilla JS, no framework), served as static files by FastAPI
  - Components: `input.js`, `dashboard.js`, `phases.js`, `subagents.js`, `sources.js`, `report.js`, `settings.js`, `history.js`
  - **New**: `library.js` — Document library management page (create/delete/upload/reindex)
  - **New**: `log-viewer.js` — Debug log viewer with phase/type filters, search, expandable details, and LLM-call latency display. Attachable to report page and history rows.
  - Infrastructure: `app.js` (router + page lifecycle), `api.js` (HTTP+SSE), `store.js` (`createStore()` event-driven state)

**Pipeline**: LangGraph `StateGraph` with **7 async nodes** in [src/backend/graph.py](src/backend/graph.py). Flow: `init → plan → split → subagents → reflection → (loop or proceed) → synthesize → cite → END`. Reflection loops back when the score is **below** the threshold, and always for failed subtasks and for reports measured as too short or under-cited, within `max_iterations`. Follow-up subtasks get new unique ids; a retried subtask keeps its id and its evidence. Persistence calls in each node are parallelized via `asyncio.gather`.

**State**: `ResearchState` (TypedDict in [src/backend/models.py](src/backend/models.py)) — query, depth profile, plan, subtasks, subagent reports, sources, iteration count, cited report, usage, document_collections, and `_subtask_report_map: dict[str, str]` (subtask_id → report) for deduplication when reflection re-runs subtasks.

**LLM routing** ([src/backend/config.py](src/backend/config.py)): each role (planner, splitter, subagent, evaluator, coordinator, reflection) can use its own provider, model and `reasoning_effort`. `llm.resolve_model()` decides: the role's setting, then the run's choice (`run_model` contextvar), then the default. `AppConfig.connect(provider)` returns the endpoint and key. Presets: gemini, openai, openrouter, anthropic, deepseek; other names go under `providers:`. `llm.list_models()` asks the provider live, so model names are not hard-coded beyond one default per preset. `chat()` shallow-copies messages before adding the date.

**Search** ([src/backend/search.py](src/backend/search.py)): SearXNG (self-hosted) via async aiohttp with a connection pool (`TCPConnector(limit=30, limit_per_host=10)`). No API key needed. Setup: [docs/searxng-setup.md](docs/searxng-setup.md). Pages: direct download (~0.2s) → shared Crawl4AI browser with `Semaphore(4)` (~4s) → standalone Chrome (~6s).

**RAG / Document Library** ([src/backend/document_store.py](src/backend/document_store.py)):
- **Singleton**: Use `get_document_store()` to get shared instance (avoids re-creating ChromaClient per call)
- **Vector DB**: Chroma (file-persistent, `~/.deep-research/chroma/`)
- **Embedding**: `library.embedding_model`, default BAAI/bge-small-zh-v1.5 (Chinese-optimized)
- **Keyword search**: bm25s + jieba Chinese tokenization
- **Fusion**: RRF (Reciprocal Rank Fusion, k=60)
- **Hybrid flow**: Chroma vector search + bm25s keyword search run **concurrently** → RRF fusion → Top-K chunks
- **Multi-collection**: All collections queried **in parallel** via `asyncio.gather`
- **Pipeline integration**: subagent stage runs SearXNG search and document library hybrid retrieval in parallel. Document sources marked `source: "document"`, quality_score floor 0.85, skip trafilatura and use chunk text directly as evidence.
- **Async parsing**: Upload API returns pending immediately; background asyncio task performs parse → chunk → embed → rebuild index
- **Re-indexing**: Supports single-document and full-collection re-indexing
- **Category filter**: Hybrid search supports filtering by category metadata

**Agents** ([src/backend/subagent.py](src/backend/subagent.py), [src/backend/planning.py](src/backend/planning.py), [src/backend/synthesis.py](src/backend/synthesis.py)):
- `generate_research_plan`: Structured JSON output with dimensions (name, scope, keywords, source_types) + output_structure
- `split_into_subtasks`: Self-heal — JSON parse failure feeds error back to LLM for retry; falls back to dimension-per-subtask
- `evaluate_sources` (tools.py): scores the not-yet-scored sources of the store in parallel batches and marks which to read in full
- `run_subagent`: ReAct loop over search (several queries per round), document library, `evaluate_sources`, `fetch_fulltext` and `submit_report`. The model refers to sources by URL and never retypes them. `submit_report` writes the report from the most relevant passages of the evidence store.
- `synthesize_report`: Single pass, truncation continuation, thin sections expanded in parallel, compliance check. Raises if there are no reports; falls back to concatenation if the model fails.
- `add_citations`: **Rule-based** (no LLM) — see synthesis.py above. Repeats within a paragraph keep the last marker. LLM-written References sections are stripped.
- `_continue_if_truncated`: Detects missing end_marker, sends continuation prompts with tail context
- `enforce_source_diversity`: Caps sources per domain (`max_sources_per_domain`). Library documents are grouped by their own path.
- `generate_broader_queries`: Strips modifiers for empty-result fallback queries

**Persistence** ([src/backend/persistence.py](src/backend/persistence.py)): Local SQLite at `~/.deep-research/history.db`. Thread-local connection pool with WAL mode + 8MB cache (no new connection per operation). `close_connections()` for shutdown cleanup. **Eight tables**: `runs`, `checkpoints`, `sources`, `subagent_reports`, `collections`, `documents`, `trace_logs`, `llm_calls`. Checkpoints written after every pipeline phase. Sources and subagent reports persisted during subagent completion. Trace logs and LLM call records written via `tracing.py` (contextvar-scoped). All persistence calls in `graph.py` nodes parallelized via `asyncio.gather`.

**SSE streaming** ([src/backend/server.py](src/backend/server.py)): `POST /api/research/stream` returns SSE stream. Events flow through `asyncio.Queue`. `_translate_event()` maps internal events to wire format.

**Parallelism**: Subagents run concurrently via `asyncio.gather`. Batch evaluations run in parallel. Search and extract use `asyncio.gather` (with `asyncio.to_thread` for sync trafilatura I/O). SQLite uses thread-local connection pool (WAL mode). Document parsing runs in background `asyncio.Task` with per-collection `asyncio.Lock`. Multi-collection queries run in parallel. Vector + BM25 searches run concurrently within each collection. Persistence calls in graph nodes parallelized via `asyncio.gather`. All sync DB calls in server.py wrapped with `asyncio.to_thread`.

**Frontend** ([src/renderer/](src/renderer/)): Single-page app with **6 pages** (Home, Dashboard, Report, History, **Library**, Settings). State via `createStore()` — `store.get/set/subscribe/reset`. Page lifecycle via `onPageCleanup(page, fn)` — navigates clean up listeners and timers. Markdown via CDN-loaded `marked.js`.

**Dashboard event flow**: `input.js` starts SSE stream via `startResearchStream()`, then `navigateTo('dashboard')`. `dashboard.js` uses dual-track updates: `pollStatus()` (2s interval) for run status/progress + `pollTimeline()` (2s interval) for detailed phase/subagent events. SSE `complete` event is handled by `handleResearchEvent()` which sets `complete=true` and calls `stopPollers()`. The stream's `onDone` callback must invoke `handleResearchDone()` to check `complete` state and `navigateTo('report')` — this is the only path that guarantees navigation when SSE ends.

**Config file** ([config.yaml.example](config.yaml.example)): Template for `~/.deep-research/config.yaml`. `save_config()` preserves unmanaged sections (providers, search) when writing. `log_level` (info/debug/warning/error) controls tracing verbosity; default is "info".

**Tracing / Observability** ([src/backend/tracing.py](src/backend/tracing.py)):
- `trace()` writes structured trace logs (phase, event_type, message, details) for the current `run_id` propagated via `contextvars`
- `trace_llm_call()` records every LLM invocation (role, provider, model, messages, response, latency)
- Log level filtering: debug stores full messages; info stores truncated previews (120/200 chars); warning/error always persisted
- Frontend `log-viewer.js` renders timeline (trace + llm_calls merged), supports phase/type filtering, keyword search, and expandable JSON details

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Backend health + provider info |
| `GET` | `/api/config` | Current configuration |
| `POST` | `/api/config` | Update configuration |
| `GET` | `/api/models` | Available LLM providers |
| `POST` | `/api/research` | Start research (returns run_id) |
| `POST` | `/api/research/stream` | Start research with SSE streaming |
| `POST` | `/api/research/{id}/cancel` | Cancel running research |
| `DELETE` | `/api/research/{id}` | Delete research run |
| `GET` | `/api/research/history` | Past research runs |
| `GET` | `/api/research/{id}/report` | Get report by run_id |
| `GET` | `/api/research/{id}/logs` | Get trace logs for a run (phase/level/type filters) |
| `GET` | `/api/research/{id}/timeline` | Merged timeline of trace logs + LLM calls |
| `GET` | `/api/collections` | List document collections |
| `POST` | `/api/collections` | Create collection |
| `DELETE` | `/api/collections/{id}` | Delete collection |
| `PATCH` | `/api/collections/{id}` | Update collection name/desc |
| `GET` | `/api/collections/{id}/documents` | List documents in collection |
| `POST` | `/api/collections/{id}/documents` | Upload document (async indexing) |
| `DELETE` | `/api/collections/{id}/documents/{doc_id}` | Delete document |
| `GET` | `/api/collections/{id}/documents/{doc_id}/download` | Download raw file |
| `POST` | `/api/collections/{id}/search` | Hybrid search within collection |
| `POST` | `/api/collections/{id}/reindex` | Re-index all documents |
| `POST` | `/api/collections/{id}/documents/{doc_id}/reindex` | Re-index single document |

## Key constraints

- SearXNG must be running for search to work (`docker compose up -d` in `~/searxng/`)
- Start server with `uv run uvicorn src.backend.server:app --host 127.0.0.1 --port 8787`, then open `http://127.0.0.1:8787` in browser
- Content extraction: direct download → Crawl4AI browser pool → Chrome fallback; no paid scraping APIs
- Text from web pages and documents is untrusted: wrap it as data in prompts, and render reports only through DOMPurify
- Connection pools: Crawl4AI browser pool, aiohttp HTTP pool, SQLite thread-local pool — do NOT create new connections per call
- `DocumentStore`: Use `get_document_store()` singleton, do NOT instantiate `DocumentStore()` directly
- `save_config()` must preserve `providers` and other unmanaged settings, and must not write environment keys to disk
- LLM messages: Always shallow-copy messages list before modification (date prefix injection in `chat()`)
