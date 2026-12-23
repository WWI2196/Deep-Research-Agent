"""Unified async LLM call routing with OpenAI-compatible API."""

import asyncio
import contextvars
import datetime
import logging
import random
import re
import time
from typing import Any

from openai import APIStatusError, AsyncOpenAI

from .config import PROVIDER_PRESETS, Connection, get_config
from .helpers import strip_llm_artifacts
from .tracing import trace_llm_call
from .usage import current_usage

logger = logging.getLogger(__name__)

# (provider, model) picked for this run on the start page; replaces the default model only
run_model: contextvars.ContextVar[tuple[str, str] | None] = contextvars.ContextVar(
    "run_model", default=None
)

# ── client cache ──────────────────────────────────────────────────────

_clients: dict[tuple[str, str], AsyncOpenAI] = {}

# Request parameters each model has rejected, learned from its 400 responses.
_rejected_params: dict[str, set[str]] = {}
_output_caps: dict[str, int] = {}


def _get_client(connection: Connection) -> AsyncOpenAI:
    key = (connection.base_url, connection.api_key)
    if key not in _clients:
        _clients[key] = AsyncOpenAI(
            # Local servers need no key, but the client refuses to start without one
            api_key=connection.api_key or "none",
            base_url=connection.base_url,
            max_retries=0,  # retries are handled in chat(), where they are traced and paced
        )
    return _clients[key]


def invalidate_client_cache() -> None:
    """Clear cached client so next call picks up config changes."""
    global _limiter
    _clients.clear()
    _limiter = None
    _rejected_params.clear()
    _output_caps.clear()


def resolve_model(role: str) -> tuple[str, str]:
    """Return (provider, model) for a role.

    A model or provider set for the role wins, then the run's choice, then the default.
    """
    cfg = get_config()
    role_cfg = cfg.get_role(role)
    if role_cfg.model:
        return role_cfg.provider or cfg.provider, role_cfg.model
    if role_cfg.provider and role_cfg.provider != cfg.provider:
        preset = PROVIDER_PRESETS.get(role_cfg.provider)
        return role_cfg.provider, preset.model if preset else ""
    return run_model.get() or (cfg.provider, cfg.default_model)


# Listed by some providers but unable to hold a text conversation
_NOT_CHAT_RE = re.compile(
    r"embed|tts|whisper|transcri|image|imagen|veo|audio|realtime|moderation|rerank|dall-e|live",
    re.IGNORECASE,
)


async def list_models(provider: str) -> list[str]:
    """Ask a provider which models the configured key can use."""
    page = await _get_client(get_config().connect(provider)).with_options(timeout=15).models.list(
        # Anthropic needs a version header and returns only 20 models by default
        **({"extra_headers": {"anthropic-version": "2023-06-01"}, "extra_query": {"limit": 1000}}
           if provider == "anthropic" else {})
    )
    ids = {m.id.removeprefix("models/") for m in page.data}  # Gemini prefixes its ids
    return sorted(i for i in ids if not _NOT_CHAT_RE.search(i))


# ── concurrency and rate pacing ───────────────────────────────────────

class _Limiter:
    """Caps in-flight requests and, optionally, spaces out request starts."""

    def __init__(self, concurrency: int, per_minute: int) -> None:
        self.semaphore = asyncio.Semaphore(concurrency)
        self._interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._next_start = 0.0

    async def pace(self) -> None:
        if not self._interval:
            return
        now = time.monotonic()
        start = max(now, self._next_start)
        self._next_start = start + self._interval
        await asyncio.sleep(start - now)


_limiter: _Limiter | None = None
_limiter_loop: asyncio.AbstractEventLoop | None = None


def _get_limiter() -> _Limiter:
    global _limiter, _limiter_loop
    loop = asyncio.get_running_loop()
    if _limiter is None or _limiter_loop is not loop:
        cfg = get_config()
        _limiter = _Limiter(cfg.max_concurrent_llm, cfg.requests_per_minute)
        _limiter_loop = loop
    return _limiter


# ── request shaping and error handling ────────────────────────────────

def _build_kwargs(
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int | None,
    reasoning_effort: str | None,
    output_limit: int = 16000,
) -> dict[str, Any]:
    rejected = _rejected_params.get(model, set())
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    # Gemini 3+ deprecates sampling parameters and degrades below its default.
    # Newer names may have no number (gemini-helium), so match all but 1.x and 2.x.
    if "temperature" not in rejected and not re.search(r"gemini-(?![12]\.)", model):
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        limit = min(max_tokens, _output_caps.get(model, output_limit))
        name = "max_completion_tokens" if "max_tokens" in rejected else "max_tokens"
        kwargs[name] = limit
    if reasoning_effort and "reasoning_effort" not in rejected:
        kwargs["reasoning_effort"] = reasoning_effort
    return kwargs


def _adapt_to_bad_request(model: str, kwargs: dict[str, Any], message: str) -> bool:
    """Learn from a 400 about one parameter. Returns True if a retry can now succeed."""
    lower = message.lower()
    limit_name = next((n for n in ("max_completion_tokens", "max_tokens") if n in kwargs), None)

    if "temperature" in lower and "temperature" in kwargs:
        _rejected_params.setdefault(model, set()).add("temperature")
        return True
    if "reasoning_effort" in lower and "reasoning_effort" in kwargs:
        _rejected_params.setdefault(model, set()).add("reasoning_effort")
        return True
    if limit_name == "max_tokens" and "max_completion_tokens" in lower:
        _rejected_params.setdefault(model, set()).add("max_tokens")
        return True
    if limit_name and limit_name in lower:
        current = kwargs[limit_name]
        stated = [int(n) for n in re.findall(r"\d{4,}", lower) if int(n) < current]
        cap = max(stated) if stated else current // 2
        if cap >= 1000:
            _output_caps[model] = cap
            return True
    return False


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return True  # connection errors, timeouts


def _retry_delay(exc: Exception, attempt: int) -> float:
    if isinstance(exc, APIStatusError):
        try:
            return min(60.0, float(exc.response.headers.get("retry-after", "")))
        except ValueError:
            pass
        # Gemini states the wait only in the message: "Please retry in 48.4s."
        if stated := re.search(r"retry in ([\d.]+)s", str(exc)):
            return min(60.0, float(stated.group(1).rstrip(".")) + 1)
        if exc.status_code == 429:
            return min(60.0, 10.0 * 2**attempt) + random.uniform(0, 2)
    return 2.0 * 2**attempt + random.uniform(0, 1)


def _read_usage(response: Any) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    return usage.prompt_tokens or 0, usage.completion_tokens or 0, cached


# ── unified async LLM call ────────────────────────────────────────────

async def chat(
    role: str,
    messages: list[dict[str, str]],
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_retries: int = 4,
) -> str:
    cfg = get_config()
    role_cfg = cfg.get_role(role)
    provider, model = resolve_model(role)
    if not model:
        raise ValueError(f"No model is set for '{provider or cfg.base_url}'. Choose one in Settings.")
    connection = cfg.connect(provider)
    client = _get_client(connection)
    limiter = _get_limiter()
    temp = temperature if temperature is not None else role_cfg.temperature

    today = datetime.date.today().isoformat()
    date_prefix = (
        f"Today's date: {today}. Use this as the current date when reasoning about "
        "time-sensitive topics."
    )
    # Shallow-copy messages to avoid mutating the caller's list
    messages = [dict(m) for m in messages]
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = messages[0]["content"] + "\n\n" + date_prefix
    else:
        messages = [{"role": "system", "content": date_prefix}, *messages]

    attempt = 0
    adaptations = 0
    while True:
        kwargs = _build_kwargs(
            model, messages, temp, max_tokens, role_cfg.reasoning_effort,
            connection.max_output_tokens,
        )
        record: dict[str, Any] = {
            "role": role,
            "messages": messages,
            "provider": provider or connection.base_url,
            "model": model,
            "temperature": kwargs.get("temperature"),
            "max_tokens": kwargs.get("max_tokens") or kwargs.get("max_completion_tokens"),
            "retry_attempt": attempt,
        }
        start = time.monotonic()
        try:
            async with limiter.semaphore:
                await limiter.pace()
                start = time.monotonic()
                response = await client.chat.completions.create(**kwargs)
        except Exception as exc:
            latency_ms = int((time.monotonic() - start) * 1000)
            await trace_llm_call(**record, latency_ms=latency_ms, error=str(exc))
            if (
                isinstance(exc, APIStatusError)
                and exc.status_code == 400
                and adaptations < 4
                and _adapt_to_bad_request(model, kwargs, str(exc))
            ):
                adaptations += 1
                continue
            if not _is_retryable(exc) or attempt >= max_retries - 1:
                raise
            delay = _retry_delay(exc, attempt)
            logger.warning(
                "LLM call [%s] attempt %d failed: %s. Retrying in %.1fs",
                role, attempt + 1, exc, delay,
            )
            await asyncio.sleep(delay)
            attempt += 1
            continue

        latency_ms = int((time.monotonic() - start) * 1000)
        content = response.choices[0].message.content if response.choices else ""
        result = strip_llm_artifacts(content or "")
        prompt_tokens, completion_tokens, cached_tokens = _read_usage(response)
        meter = current_usage.get()
        if meter is not None:
            meter.add(role, model, prompt_tokens, completion_tokens, cached_tokens)
        await trace_llm_call(
            **record,
            response=result,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )
        return result
