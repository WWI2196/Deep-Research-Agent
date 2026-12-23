# Deep Research Agent

A multi-agent deep research system that plans, searches, reads, reflects, and synthesizes high-quality cited reports.

**Web app**: Python FastAPI + LangGraph backend, Vanilla JS browser frontend. Self-hosted search, local document library RAG, zero paid scraping APIs.

## Quick Start

### Prerequisites

- Python 3.12+ with [uv](https://docs.astral.sh/uv/)
- Docker (for SearXNG)
- An API key for Gemini, OpenAI, Anthropic, DeepSeek, OpenRouter, or any other OpenAI-compatible endpoint
- (Optional) Chromium, for pages that need JavaScript: run `uv run playwright install chromium` after `uv sync`

### 1. Clone and install

```bash
git clone <repo-url> && cd deep-research-agent
uv sync
```

### 2. Add your API key

For Gemini, create a key in [Google AI Studio](https://aistudio.google.com/apikey), then put it in a file named `.env` in the project folder (git ignores it):

```bash
GEMINI_API_KEY=your-key
```

That is enough to start. The other providers work the same way through `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY`. If you set more than one, choose with `LLM_PROVIDER=gemini`.

For more control, copy [config.yaml.example](config.yaml.example) to `~/.deep-research/config.yaml`:

```yaml
llm:
  provider: gemini
  model: gemini-3.8-flash
  requests_per_minute: 10      # for free tiers with a low limit

providers:                     # optional: more providers to choose from
  openai: { api_key: ${OPENAI_API_KEY} }
  ollama: { base_url: http://127.0.0.1:11434/v1 }

roles:                         # optional: another model for some steps
  evaluator: { model: gemini-3.1-flash-lite }
  coordinator: { provider: openai, model: gpt-6.2-sol }
```

Settings are read in this order: environment variable, `config.yaml`, built-in default.

### Choosing models

You can use any model your provider offers. The Settings page lists the models your key can use, asked live from the provider, and also accepts any name you type. It can set:

- the default provider and model
- a different provider and model for each step, for example a cheap one to score sources
- a server of your own, such as Ollama, LM Studio or vLLM, by its address

The start page can switch provider and model for a single run. Steps with their own model keep it.

### 3. Start SearXNG

Follow [docs/searxng-setup.md](docs/searxng-setup.md). JSON output must be turned on, because SearXNG disables it by default. Check it with:

```bash
curl "http://127.0.0.1:8080/search?q=test&format=json"
```

### 4. Run

```bash
uv run uvicorn src.backend.server:app --host 127.0.0.1 --port 8787
# Then open http://127.0.0.1:8787 in your browser
```

The app has no login, so keep it on `127.0.0.1`.

## Pipeline

```
User Query
  │
  ▼
init → plan → split → subagents → reflection → synthesize → cite → END
                          ▲            │
                          └── gaps ────┘
```

- **init**: Checks that SearXNG answers before any model call is paid for
- **plan**: Structured research plan (dimensions, keywords, source types)
- **split**: Break into parallel subtasks (up to 3, 6 or 8, by depth)
- **subagents**: Each one searches the web and your document library, scores sources, reads the best pages, and writes a cited report from the passages most relevant to its subtask. Subagents share searches and pages, so nothing is fetched twice.
- **reflection**: Scores the reports. Low scores, failed subtasks and reports that are too short or have too few citations are researched again, up to the depth's limit.
- **synthesize**: One final report, with recovery when the model is cut off and extra depth for thin sections
- **cite**: Numbers the citations. Links the research never returned are removed. Sources known only from a search preview are marked as such.

| Depth | Subtasks | Research passes | Use for |
|---|---|---|---|
| 1 Quick | up to 3 | 1 | An overview with the fewest model calls |
| 2 Balanced | up to 6 | up to 2 | Most questions |
| 3 Deep | up to 8 | up to 3 | Broad or high-stakes questions |

Reports are written in the language of the question unless you choose one.

## Cost

Each report shows its number of model calls and tokens. To see the cost as well, add your model's prices (USD per million tokens) under `llm.prices` in `config.yaml`.

## Document Library (RAG)

Upload PDF, DOCX, TXT, MD, or HTML files into collections. The system uses:
- **Chroma** vector store (semantic search)
- **bm25s** + jieba (keyword search, including Chinese)
- **RRF fusion** to combine both

Every chunk is indexed together with its document name and headings, so a passage can be found by the section it sits in. With `library.contextual_chunks: true`, the model also writes a short description of each chunk before indexing ([contextual retrieval](https://www.anthropic.com/research/contextual-retrieval)). This improves search but costs one model call per chunk.

The default embedding model is tuned for Chinese. For mainly English documents, set `library.embedding_model: BAAI/bge-small-en-v1.5`. Re-index your collections after changing either setting, and once after upgrading from an earlier version.

## What leaves your machine

- **Your model provider** receives your question, the web text gathered for it, and matching passages from the libraries you select.
- **SearXNG** passes search queries on to public search engines.
- **Websites** are visited directly from your computer when their pages are read.
- **jsDelivr** serves two scripts to the browser page (`marked` and `DOMPurify`), pinned to exact versions.

Reports, history and documents stay in `~/.deep-research/` and `research-output/`. Page text is treated as untrusted: it is marked as data in prompts, cleaned before display, and links to private network addresses are never opened.

## Development

```bash
uv sync --group dev
uv run pytest          # offline: uses a local stand-in for the model, search and web
uv run ruff check src/ tests/
```

## License

MIT
