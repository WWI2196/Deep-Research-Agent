"""Lightweight ReAct agent loop for the planner and research subagents.

Implements think → act → observe cycles without nesting LangGraph,
keeping debugging simple and preserving existing test stability.

LLM output format (JSON):
  {
    "thought": "reasoning about what to do next",
    "action": "tool_name",
    "action_input": {"arg1": "value1", ...}
  }

Or termination:
  {
    "thought": "I have gathered enough evidence...",
    "final_answer": "..."
  }

An agent may also be given a *terminal tool*. Calling it ends the run with the
tool's output as the answer, so the model never has to repeat a long report.
"""

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from .helpers import extract_json
from .models import DepthProfile, get_depth_profile
from .tools import SEARCH_TOOLS, Tool
from .tracing import trace

logger = logging.getLogger(__name__)

MAX_STEPS_DEFAULT = 15
MAX_OBSERVATION_CHARS = 9000

# Old observations are cleared in batches rather than one per step, because every
# edit to earlier messages invalidates the provider's prompt cache from there on.
CLEAR_THRESHOLD_CHARS = 36000
KEEP_RECENT_OBSERVATIONS = 3
_CLEARED = (
    "[Older observation cleared to save context. The sources are still stored and "
    "will be available when the report is written.]"
)

ChatFn = Callable[..., Awaitable[str]]


async def run_react_agent(
    system_prompt: str,
    user_prompt: str,
    tools: list[Tool],
    chat_fn: ChatFn,
    max_steps: int = MAX_STEPS_DEFAULT,
    temperature: float = 0.3,
    role: str = "subagent",
    subtask_id: str | None = None,
    max_search_rounds: int | None = None,
    depth_profile: DepthProfile | None = None,
    terminal_tool: str | None = None,
) -> dict[str, Any]:
    """Run a ReAct agent loop.

    Args:
        system_prompt: The system prompt defining the agent's role.
        user_prompt: The initial user request.
        tools: Tool instances from tools.py.
        chat_fn: Async function to call the LLM (typically ``chat`` from llm.py).
        max_steps: Maximum number of tool-use iterations before forced termination.
        temperature: LLM sampling temperature.
        role: Role label passed to chat_fn (e.g. "subagent", "planner").
        subtask_id: Optional subtask identifier added to trace events.
        max_search_rounds: Override the depth profile's search budget.
        depth_profile: Depth-aware configuration.
        terminal_tool: Name of a tool that ends the run. Its result must contain
            "report", which becomes the final answer. It is also called directly
            when the step budget runs out.

    Returns:
        dict with:
          - final_answer: str
          - tool_calls: list[dict]  # what was called, without the returned content
          - steps_taken: int
          - error: str, only on failure
    """
    if depth_profile is None:
        depth_profile = get_depth_profile(2)
    tool_map = {t.name: t for t in tools}
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": f"{system_prompt}\n\n{_describe_tools(tools, terminal_tool)}",
        },
        {"role": "user", "content": user_prompt},
    ]
    tool_calls: list[dict[str, Any]] = []
    rounds_left = (
        max_search_rounds if max_search_rounds is not None else depth_profile.max_search_rounds
    )
    extra_round_given = False

    async def _tr(
        event_type: str, message: str, details: dict[str, Any] | None = None, level: str = "debug",
    ) -> None:
        d = dict(details or {})
        if subtask_id:
            d["subtask_id"] = subtask_id
        await trace("subagents", event_type, message, d, level=level)

    async def _run_tool(name: str, args: dict[str, Any], step: int) -> dict[str, Any]:
        await _tr("react_act", f"Executing {name}", {
            "step": step, "tool": name, "input_preview": str(args)[:200],
        })
        result = await tool_map[name].execute(**args)
        tool_calls.append({
            "step": step, "tool": name, "input": args,
            "success": result["success"], "error": result["error"],
        })
        return result

    def _done(answer: str, steps: int, error: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {
            "final_answer": answer, "tool_calls": tool_calls, "steps_taken": steps,
        }
        if error:
            out["error"] = error
        return out

    for step in range(1, max_steps + 1):
        if step == max_steps and step > 1:
            messages.append({"role": "user", "content": (
                "[SYSTEM] This is your last step. "
                + (f"Call {terminal_tool} now." if terminal_tool else "Give your final_answer now.")
            )})

        try:
            response = await chat_fn(role=role, messages=messages, temperature=temperature)
        except Exception as exc:
            logger.error("ReAct LLM call failed at step %d: %s", step, exc)
            await _tr("react_error", f"LLM call failed: {exc}", level="error")
            return _done("", step, f"LLM call failed: {exc}")

        parsed = _parse_react_output(response)
        if parsed is None:
            messages.append({"role": "assistant", "content": response[:2000]})
            messages.append({"role": "user", "content": (
                "That was not valid JSON, so nothing was run. Reply with one JSON object in the "
                "format given in your instructions, with no text around it."
            )})
            continue

        if parsed.get("final_answer"):
            final = parsed["final_answer"]
            if not isinstance(final, str):
                final = json.dumps(final, ensure_ascii=False)
            await _tr("react_complete", f"ReAct complete after {step} steps", {
                "steps": step, "report_length": len(final),
            })
            return _done(final, step)

        action = parsed.get("action", "")
        action_input = parsed.get("action_input") or {}
        messages.append({"role": "assistant", "content": json.dumps(
            {"thought": parsed.get("thought", ""), "action": action, "action_input": action_input},
            ensure_ascii=False,
        )})

        def _observe(text: str) -> None:
            messages.append({"role": "user", "content": f"Observation:\n{text}"})

        if action not in tool_map or not isinstance(action_input, dict):
            _observe(
                f"Unknown tool or malformed action_input: '{action}'. "
                f"Available tools: {', '.join(tool_map)}."
            )
            await _tr("react_tool_error", f"Unknown tool: {action}", level="warning")
            continue

        is_search = action in SEARCH_TOOLS
        if is_search and rounds_left <= 0:
            for name in SEARCH_TOOLS:
                tool_map.pop(name, None)
            _observe(
                "Search budget used up, so the search tools are now off. Continue with what "
                "you have: " + ", ".join(tool_map or ["final_answer"]) + "."
            )
            await _tr("react_guard", "Blocked search: budget used up", {"step": step}, "warning")
            continue

        result = await _run_tool(action, action_input, step)

        if action == terminal_tool:
            if result["success"]:
                report = result["result"]["report"]
                await _tr("react_complete", f"ReAct complete after {step} steps", {
                    "steps": step, "report_length": len(report),
                })
                return _done(report, step)
            _observe(f"{action} failed: {result['error']}")
            continue

        observation = _format_observation(result)
        if is_search:
            rounds_left -= 1
            found = len((result["result"] or {}).get("results", [])) if result["success"] else 0
            if found < 3 and not extra_round_given:
                extra_round_given = True
                rounds_left += 1
                observation += "\n\nFew results. Try a broader or differently worded query."
            observation += f"\n\n[Search rounds left: {rounds_left}]"
        _observe(observation)
        await _tr("react_observe", f"Observation from {action}", {
            "step": step, "tool": action, "success": result["success"],
            "observation_preview": observation[:200],
        })
        _clear_old_observations(messages)

    await _tr("react_max_steps", f"Max steps reached ({max_steps})", level="warning")
    if terminal_tool:
        result = await _run_tool(terminal_tool, {}, max_steps)
        if result["success"]:
            return _done(result["result"]["report"], max_steps)
        return _done("", max_steps, result["error"])
    return _done("", max_steps, f"Reached max_steps ({max_steps}) without producing final_answer")


def _describe_tools(tools: list[Tool], terminal_tool: str | None) -> str:
    """Build the prompt section describing the tools and the reply format."""
    lines = ["Tools:"]
    for t in tools:
        params = ", ".join(f"{k}: {v}" for k, v in t.params_schema.items()) or "none"
        lines.append(f"- {t.name}: {t.description} (params: {params})")
    lines += [
        "",
        "Reply with exactly one JSON object and nothing else, no markdown fences:",
        '{"thought": "...", "action": "<tool name>", "action_input": {"<param>": "<value>"}}',
    ]
    if terminal_tool:
        lines.append(f"Finish by calling {terminal_tool}.")
    else:
        lines.append('To finish, reply {"thought": "...", "final_answer": "..."} instead.')
    return "\n".join(lines)


def _parse_react_output(text: str) -> dict[str, Any] | None:
    """Parse LLM output into ReAct structure. Handles raw JSON and markdown-wrapped JSON."""
    text = text.strip()
    for candidate in (text, extract_json(text)):
        try:
            # strict=False accepts the raw newlines models put inside long strings
            parsed = json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _format_observation(result: dict[str, Any]) -> str:
    """Tools return their own observation text; anything else is dumped as JSON."""
    if not result["success"]:
        return f"Tool execution failed: {result['error']}"
    data = result["result"] or {}
    text = data.get("observation") or json.dumps(data, ensure_ascii=False, default=str)
    if len(text) > MAX_OBSERVATION_CHARS:
        text = text[:MAX_OBSERVATION_CHARS] + "\n[Observation truncated]"
    return text


def _clear_old_observations(messages: list[dict[str, str]]) -> None:
    """Replace all but the latest observations with a stub once the transcript is long."""
    if sum(len(m["content"]) for m in messages[2:]) <= CLEAR_THRESHOLD_CHARS:
        return
    observations = [
        i for i, m in enumerate(messages)
        if i >= 2 and m["role"] == "user" and m["content"].startswith("Observation:")
    ]
    for i in observations[:-KEEP_RECENT_OBSERVATIONS]:
        messages[i] = {"role": "user", "content": f"Observation:\n{_CLEARED}"}
