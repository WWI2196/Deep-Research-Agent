"""Search layer — SearXNG for search, Crawl4AI for content extraction.

Always returns ``{"data": [...]}`` shape for search, plain markdown for extract.

Optimizations:
- SearXNG: async via aiohttp with persistent connection pool (no sync urlopen).
- Crawl4AI: singleton browser pool with asyncio.Semaphore for concurrency control.
  Browser is started once and reused across extractions, avoiding per-URL startup cost.
"""

import asyncio
import io
import ipaddress
import json
import logging
import os
import re
import socket
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urljoin, urlparse

import aiohttp

logger = logging.getLogger(__name__)

SEARXNG_BASE = os.environ.get("SEARXNG_BASE", "http://127.0.0.1:8080")

_MAX_PAGE_BYTES = 15_000_000
_MAX_REDIRECTS = 5
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
}


class SearchUnavailableError(RuntimeError):
    """SearXNG could not be reached or refused the request."""


class _PageUnusableError(Exception):
    """The page must not be retried, in the browser or otherwise."""


class RunCache:
    """Memo shared by all subagents of one run.

    Concurrent requests for the same key share one underlying call, so two
    subagents that search or open the same thing at once only pay for it once.
    """

    def __init__(self) -> None:
        self._tasks: dict[Any, asyncio.Future] = {}

    async def get(self, key: Any, factory: Callable[[], Awaitable[Any]]) -> Any:
        task = self._tasks.get(key)
        if task is None:
            task = asyncio.ensure_future(factory())
            self._tasks[key] = task
        try:
            return await asyncio.shield(task)
        except Exception:
            self._tasks.pop(key, None)
            raise


async def _is_public_url(url: str) -> bool:
    """Reject anything but http(s) URLs whose host resolves only to public addresses.

    Page URLs come from search results and model output, so without this check a
    hostile page could steer the agent into reading services on the local network.
    """
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    if os.environ.get("ALLOW_PRIVATE_URLS") == "1":
        return True
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            parts.hostname, None, type=socket.SOCK_STREAM,
        )
    except (OSError, UnicodeError):
        return False
    return all(ipaddress.ip_address(i[4][0].split("%")[0]).is_global for i in infos)


# ── Shared aiohttp session (connection pool for SearXNG + general HTTP) ──

_http_session: aiohttp.ClientSession | None = None
_http_session_lock = asyncio.Lock()


async def _get_http_session() -> aiohttp.ClientSession:
    """Return a lazily-initialised aiohttp session with connection pooling."""
    global _http_session
    if _http_session is None or _http_session.closed:
        async with _http_session_lock:
            if _http_session is None or _http_session.closed:
                connector = aiohttp.TCPConnector(
                    limit=30,
                    limit_per_host=10,
                    ttl_dns_cache=300,
                    enable_cleanup_closed=True,
                )
                timeout = aiohttp.ClientTimeout(total=15)
                _http_session = aiohttp.ClientSession(
                    connector=connector,
                    timeout=timeout,
                    headers={"User-Agent": "DeepResearchAgent/1.0"},
                )
    return _http_session


# ── Crawl4AI browser pool ─────────────────────────────────────────

_crawler = None
_crawler_lock = asyncio.Lock()
_crawl_semaphore = asyncio.Semaphore(4)  # max concurrent browser extractions


async def _get_crawler():
    """Return a lazily-initialised shared Crawl4AI crawler (browser stays alive)."""
    global _crawler
    if _crawler is not None:
        return _crawler
    async with _crawler_lock:
        if _crawler is not None:
            return _crawler
        from crawl4ai import AsyncWebCrawler, BrowserConfig

        browser_conf = BrowserConfig(headless=True, verbose=False)
        crawler = AsyncWebCrawler(config=browser_conf)
        await crawler.__aenter__()
        _crawler = crawler
        logger.info("Crawl4AI browser pool initialised")
        return _crawler


async def _reset_crawler():
    """Destroy and re-create the browser on next call (e.g. after crash)."""
    global _crawler
    async with _crawler_lock:
        if _crawler is not None:
            try:
                await _crawler.__aexit__(None, None, None)
            except Exception:
                pass
            _crawler = None


async def cleanup():
    """Release all shared resources — call on server shutdown."""
    global _http_session, _crawler
    if _http_session is not None:
        try:
            await _http_session.close()
        except Exception:
            pass
        _http_session = None
    if _crawler is not None:
        try:
            await _crawler.__aexit__(None, None, None)
        except Exception:
            pass
        _crawler = None
    logger.info("search module resources cleaned up")


# ── SearXNG search (async) ──────────────────────────────────────

async def _searxng_search(query: str, limit: int = 10) -> dict[str, Any]:
    """Search via self-hosted SearXNG JSON API (70+ engines aggregated).

    Raises SearchUnavailableError when SearXNG itself is the problem, so that an
    outage is not mistaken for a query with no results.
    """
    params = {"q": query, "format": "json", "categories": "general, science"}
    try:
        session = await _get_http_session()
        async with session.get(
            f"{SEARXNG_BASE}/search", params=params,
        ) as resp:
            status = resp.status
            raw = await resp.text()
    except (aiohttp.ClientError, TimeoutError) as exc:
        raise SearchUnavailableError(
            f"Cannot reach SearXNG at {SEARXNG_BASE}. Start it, or set SEARXNG_BASE. ({exc})"
        ) from exc
    if status == 403:
        raise SearchUnavailableError(
            f"SearXNG at {SEARXNG_BASE} refused a JSON request (HTTP 403). "
            "Add 'json' under search.formats in its settings.yml."
        )
    if status != 200:
        raise SearchUnavailableError(f"SearXNG at {SEARXNG_BASE} returned HTTP {status}.")

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SearchUnavailableError(f"SearXNG at {SEARXNG_BASE} returned invalid JSON.") from exc

    results = payload.get("results", [])
    items: list[dict] = []
    for r in results[:limit]:
        items.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "description": r.get("content", "") or r.get("snippet", ""),
            "score": r.get("score", 0),
            "engines": r.get("engines", []),
            "category": r.get("category", ""),
            "source": "searxng",
        })
    return {"data": items}


# ── Page download ───────────────────────────────────────────────

async def _download(url: str) -> tuple[bytes, str] | None:
    """Fetch a page through the shared pool, checking every redirect target.

    Returns (body, content type), or None if a real browser might still succeed.
    Raises _PageUnusableError for missing, oversized and non-public pages.
    """
    session = await _get_http_session()
    for _ in range(_MAX_REDIRECTS + 1):
        if not await _is_public_url(url):
            raise _PageUnusableError(f"non-public URL {url[:80]}")
        async with session.get(url, headers=_BROWSER_HEADERS, allow_redirects=False) as resp:
            if resp.status in (301, 302, 303, 307, 308):
                url = urljoin(url, resp.headers.get("Location", ""))
                continue
            if resp.status in (404, 410):
                raise _PageUnusableError(f"HTTP {resp.status}")
            if resp.status != 200:
                return None
            body = bytearray()
            async for block in resp.content.iter_chunked(65536):
                body.extend(block)
                if len(body) > _MAX_PAGE_BYTES:
                    raise _PageUnusableError("page too large")
            return bytes(body), resp.content_type
    raise _PageUnusableError("too many redirects")


def _parse_pdf(content: bytes) -> str | None:
    try:
        import pdfplumber
    except ImportError:
        logger.warning("pdfplumber not installed; PDF extraction disabled")
        return None
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages[:30]]
    return "\n\n".join(filter(None, pages)).strip() or None


def _parse_html(content: bytes) -> str | None:
    import trafilatura

    return trafilatura.extract(
        content, include_links=False, include_tables=True, favor_recall=True,
    )


def _resolve_url(url: str) -> str:
    """Resolve special URLs to extraction-friendly forms.

    - arXiv abs pages -> PDF direct link
    """
    arxiv_match = re.match(r"https?://arxiv\.org/abs/([\d\.]+)", url)
    if arxiv_match:
        return f"https://arxiv.org/pdf/{arxiv_match.group(1)}.pdf"
    return url


# ── Crawl4AI async extraction (pool-based) ──────────────────────

async def extract_async(url: str, min_length: int = 500) -> str | None:
    """Fetch page content. Downloads and parses first, falls back to a browser.

    trafilatura handles most static HTML pages in ~0.2s, pdfplumber handles PDFs.
    Crawl4AI (browser pool) is only used for JS-heavy pages that yield little text.
    """
    resolved = _resolve_url(url)
    text: str | None = None
    try:
        page = await _download(resolved)
    except _PageUnusableError as exc:
        logger.info("Skipped %s: %s", resolved[:80], exc)
        return None
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        logger.debug("Download failed for %s: %s", resolved[:60], exc)
        page = None

    if page is not None:
        content, content_type = page
        is_pdf = content_type == "application/pdf" or content.startswith(b"%PDF-")
        try:
            text = await asyncio.to_thread(_parse_pdf if is_pdf else _parse_html, content)
        except Exception as exc:
            logger.warning("Parsing failed for %s: %s", resolved[:60], exc)
        if is_pdf or (text and len(text) >= min_length):
            return text

    # Slow path: Crawl4AI browser pool (for JS-rendered pages)
    try:
        from crawl4ai import CacheMode, CrawlerRunConfig
    except ImportError:
        logger.warning("crawl4ai not installed; extract disabled")
        return text if text else None

    run_conf = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)

    async with _crawl_semaphore:
        try:
            crawler = await _get_crawler()
            result = await asyncio.wait_for(
                crawler.arun(url=resolved, config=run_conf),
                timeout=15,
            )
            final_url = getattr(result, "redirected_url", None) or resolved
            if not await _is_public_url(final_url):
                logger.info("Skipped %s: redirected to a non-public URL", resolved[:80])
                return None
            if result and result.markdown:
                md = result.markdown
                if hasattr(md, "raw_markdown"):
                    md = md.raw_markdown
                if md and len(md.strip()) >= min_length:
                    return md.strip()
                return md.strip() if md else (text if text else None)
            return text if text else None
        except TimeoutError:
            logger.warning("Crawl4AI pool timeout for %s", resolved[:60])
            fallback = await _extract_chrome_fallback(resolved, run_conf)
            return fallback or text
        except Exception as exc:
            logger.warning("Crawl4AI pool failed for %s: %s — resetting pool", resolved[:60], exc)
            await _reset_crawler()
            fallback = await _extract_chrome_fallback(resolved, run_conf)
            return fallback or text


async def _extract_chrome_fallback(url: str, run_conf) -> str | None:
    """Fallback: standalone Crawl4AI with system Chrome channel."""
    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig

        browser_conf = BrowserConfig(headless=True, verbose=False, channel="chrome")
        async with AsyncWebCrawler(config=browser_conf) as crawler:
            result = await asyncio.wait_for(
                crawler.arun(url=url, config=run_conf),
                timeout=20,
            )
            final_url = getattr(result, "redirected_url", None) or url
            if result and result.markdown and await _is_public_url(final_url):
                md = result.markdown
                if hasattr(md, "raw_markdown"):
                    md = md.raw_markdown
                return md.strip() if md else None
        return None
    except Exception:
        return None


# ── Public API ───────────────────────────────────────────────────

async def search(query: str, limit: int = 10) -> dict[str, Any]:
    """Search via SearXNG (async). Raises SearchUnavailableError if it is down."""
    return await _searxng_search(query, limit=limit)


async def check_search() -> None:
    """Raise SearchUnavailableError if SearXNG is not ready to answer JSON queries."""
    await _searxng_search("test", limit=1)
