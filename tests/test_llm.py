import httpx
import pytest
from openai import APIStatusError

from src.backend import llm


def api_error(status: int, message: str, headers: dict | None = None) -> APIStatusError:
    request = httpx.Request("POST", "http://llm.test")
    return APIStatusError(
        message, response=httpx.Response(status, headers=headers, request=request), body=None,
    )


class ScriptedClient:
    """Stands in for AsyncOpenAI: raises or returns each scripted item in turn."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        message = type("M", (), {"content": item})
        return type("R", (), {"choices": [type("C", (), {"message": message})], "usage": None})


@pytest.fixture
def scripted(monkeypatch):
    sleeps = []

    async def _sleep(seconds):
        sleeps.append(seconds)

    def _make(*script):
        client = ScriptedClient(script)
        client.sleeps = sleeps
        monkeypatch.setattr(llm, "_get_client", lambda _connection: client)
        monkeypatch.setattr(llm.asyncio, "sleep", _sleep)
        return client

    return _make


MESSAGES = [{"role": "user", "content": "hi"}]


async def test_output_cap_is_learned_from_the_error(scripted):
    client = scripted(
        api_error(400, "max_tokens is too large: 30000. This model supports at most 4096"),
        "ok", "again",
    )
    assert await llm.chat("planner", MESSAGES, max_tokens=30000) == "ok"
    await llm.chat("planner", MESSAGES, max_tokens=30000)
    assert [c["max_tokens"] for c in client.calls] == [30000, 4096, 4096]


async def test_rejected_parameters_are_dropped(scripted):
    client = scripted(
        api_error(400, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."),
        api_error(400, "Unsupported value: 'temperature' does not support 0.2"),
        "ok",
    )
    assert await llm.chat("planner", MESSAGES, max_tokens=500) == "ok"
    assert "temperature" not in client.calls[-1]
    assert client.calls[-1]["max_completion_tokens"] == 500


async def test_rate_limit_waits_as_told(scripted):
    client = scripted(api_error(429, "slow down", {"retry-after": "7"}), "ok")
    assert await llm.chat("planner", MESSAGES) == "ok"
    assert client.sleeps == [7.0]


async def test_wait_stated_in_the_message_is_used(scripted):
    client = scripted(api_error(429, "Quota exceeded. Please retry in 48.5s."), "ok")
    assert await llm.chat("planner", MESSAGES) == "ok"
    assert client.sleeps == [49.5]


async def test_bad_key_fails_at_once(scripted):
    client = scripted(api_error(401, "bad key"))
    with pytest.raises(APIStatusError):
        await llm.chat("planner", MESSAGES)
    assert len(client.calls) == 1


async def test_callers_messages_are_not_changed(scripted):
    scripted("ok")
    messages = [{"role": "system", "content": "sys"}]
    await llm.chat("planner", messages)
    assert messages == [{"role": "system", "content": "sys"}]


def test_model_choice_order(write_config):
    write_config({
        "llm": {"provider": "gemini", "model": "main"},
        "providers": {"local": {"base_url": "http://127.0.0.1:11434/v1"}},
        "roles": {
            "evaluator": {"model": "cheap"},
            "splitter": {"provider": "openai"},
            "reflection": {"provider": "local", "model": "llama"},
        },
    })
    assert llm.resolve_model("planner") == ("gemini", "main")
    assert llm.resolve_model("evaluator") == ("gemini", "cheap")
    assert llm.resolve_model("splitter")[0] == "openai"
    token = llm.run_model.set(("deepseek", "picked"))
    try:
        assert llm.resolve_model("planner") == ("deepseek", "picked")
        assert llm.resolve_model("reflection") == ("local", "llama")
    finally:
        llm.run_model.reset(token)


def test_no_temperature_for_gemini_3():
    assert "temperature" not in llm._build_kwargs("gemini-3.8-flash", [], 0.2, None, None)
    assert "temperature" not in llm._build_kwargs("gemini-helium", [], 0.2, None, None)
    assert "temperature" in llm._build_kwargs("gemini-2.5-flash", [], 0.2, None, None)
