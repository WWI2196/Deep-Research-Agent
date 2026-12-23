import json

from src.backend.react_agent import _CLEARED, run_react_agent
from src.backend.tools import Tool


class StubTool(Tool):
    description = "stub"
    params_schema: dict = {}

    def __init__(self, name, result):
        self.name = name
        self.result = result
        self.calls = 0

    async def execute(self, **_):
        self.calls += 1
        return {"success": True, "result": self.result, "error": ""}


def scripted_chat(*actions):
    seen, script = [], list(actions)

    async def chat(messages, **_):
        seen.append([dict(m) for m in messages])
        item = script.pop(0) if len(script) > 1 else script[0]
        return item if isinstance(item, str) else json.dumps(item)

    chat.seen = seen
    return chat


SEARCH = {"thought": "", "action": "searxng_search", "action_input": {}}
SUBMIT = {"thought": "", "action": "submit_report", "action_input": {}}


def make_tools(observation="found"):
    return [
        StubTool("searxng_search", {"observation": observation, "results": [1, 2, 3]}),
        StubTool("submit_report", {"report": "THE REPORT"}),
    ]


async def run(chat, tools, **kwargs):
    return await run_react_agent(
        "sys", "user", tools, chat, terminal_tool="submit_report", **kwargs,
    )


async def test_terminal_tool_ends_the_run():
    out = await run(scripted_chat(SEARCH, SUBMIT), make_tools())
    assert (out["final_answer"], out["steps_taken"]) == ("THE REPORT", 2)


async def test_search_budget_is_enforced_and_report_still_written():
    tools = make_tools()
    out = await run(scripted_chat(SEARCH), tools, max_steps=6, max_search_rounds=2)
    assert tools[0].calls == 2
    assert out["final_answer"] == "THE REPORT"


async def test_invalid_json_is_reported_back():
    chat = scripted_chat("not json", SUBMIT)
    assert (await run(chat, make_tools()))["final_answer"] == "THE REPORT"
    assert "not valid JSON" in chat.seen[1][-1]["content"]


async def test_old_observations_are_cleared_but_recent_ones_kept():
    chat = scripted_chat(*[SEARCH] * 7, SUBMIT)
    await run(chat, make_tools("x" * 8000), max_search_rounds=9)
    last = [m["content"] for m in chat.seen[-1] if m["content"].startswith("Observation:")]
    assert _CLEARED in last[0]
    assert all(_CLEARED not in text for text in last[-3:])
