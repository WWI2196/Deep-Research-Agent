"""Per-run token accounting.

One ``UsageMeter`` is created per research run and carried by a contextvar, so
every LLM call made on behalf of the run (including parallel subagents) adds to
the same totals.
"""

import contextvars
from typing import Any

from .config import get_config


class UsageMeter:
    def __init__(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.by_role: dict[str, dict[str, int]] = {}
        self._cost = 0.0
        self._unpriced = False

    def add(self, role: str, model: str, prompt: int, completion: int, cached: int) -> None:
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cached_tokens += cached
        entry = self.by_role.setdefault(role, {"calls": 0, "prompt": 0, "completion": 0})
        entry["calls"] += 1
        entry["prompt"] += prompt
        entry["completion"] += completion

        price = get_config().prices.get(model)
        if not price:
            self._unpriced = True
            return
        input_price = float(price.get("input", 0))
        cached_price = float(price.get("cached", input_price))
        self._cost += (
            (prompt - cached) * input_price
            + cached * cached_price
            + completion * float(price.get("output", 0))
        ) / 1_000_000

    def to_dict(self) -> dict[str, Any]:
        """Totals; ``cost_usd`` is None unless every model used has a configured price."""
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "by_role": self.by_role,
            "cost_usd": None if self._unpriced or not self.calls else round(self._cost, 4),
        }


current_usage: contextvars.ContextVar[UsageMeter | None] = contextvars.ContextVar(
    "current_usage", default=None
)
