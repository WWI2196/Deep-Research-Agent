"""Unified async LLM call routing with OpenAI-compatible API."""

import asyncio
import datetime
import logging
import random
import re
import time
from typing import Any

from openai import APIStatusError, AsyncOpenAI

from .config import get_config
from .helpers import strip_llm_artifacts
from .tracing import trace_llm_call
from .usage import current_usage

logger = logging.getLogger(__name__)

# ── single client cache ───────────────────────────────────────────────

_client: AsyncOpenAI | None = None
_client_cfg_key: str = ""

# Request parameters each model has rejected, learned from its 400 responses.
_rejected_params: dict[str, set[str]] = {}
_output_caps: dict[str, int] = {}


def _get_client() -> AsyncOpenAI:
    global _client, _client_cfg_key
    cfg = get_config()
    key = f"{cfg.base_url}:{cfg.api_key}"
    if _client is None or _client_cfg_key != key:
        # Retries are handled in chat(), where they are traced and paced.
        _client = AsyncOpenAI(api_key=cfg.api_key, base_url=cfg.base_url, max_retries=0)
        _client_cfg_key = key
    return _client


def invalidate_client_cache() -> None:
    """Clear cached client so next call picks up config changes."""
    global _client, _client_cfg_key, _limiter
    _client = None
    _client_cfg_key = ""
    _limiter = None
    _rejected_params.clear()
    _output_caps.clear()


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
) -> dict[str, Any]:
    rejected = _rejected_params.get(model, set())
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    # Gemini 3+ deprecates sampling parameters and degrades below its default.
    if "temperature" not in rejected and not re.search(r"gemini-([3-9]|\d{2})", model):
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        limit = min(max_tokens, _output_caps.get(model, get_config().max_output_tokens))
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
    client = _get_client()
    limiter = _get_limiter()
    temp = temperature if temperature is not None else role_cfg.temperature
    model = role_cfg.model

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
        kwargs = _build_kwargs(model, messages, temp, max_tokens, role_cfg.reasoning_effort)
        record: dict[str, Any] = {
            "role": role,
            "messages": messages,
            "provider": cfg.base_url,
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
