"""Whole runs against local stand-ins for the model, SearXNG and the web."""

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from src.backend import search
from src.backend.graph import build_and_run_graph
from src.backend.persistence import get_run_by_id, get_run_report
from tests.fake_services import FakeServices


@pytest.fixture
def services(monkeypatch, write_config, tmp_path):
    fake = FakeServices()
    with fake.running():
        monkeypatch.setenv("ALLOW_PRIVATE_URLS", "1")
        monkeypatch.setattr(search, "SEARXNG_BASE", fake.base)
        monkeypatch.setattr(search, "_http_session", None)
        monkeypatch.setattr(search, "_http_session_lock", asyncio.Lock())
        monkeypatch.chdir(tmp_path)
        write_config({"llm": {
            "base_url": f"{fake.base}/v1", "api_key": "k", "model": "fake",
            "prices": {"fake": {"input": 1.0, "output": 2.0}},
        }})
        yield fake


async def run(**state):
    events = []

    async def on_event(event):
        events.append(event)

    try:
        final = await build_and_run_graph(
            {"user_query": "Which battery is best?", "run_id": "r1", **state}, on_event,
        )
    finally:
        await search.cleanup()
    return final, events


def launches(events):
    return [[a["id"] for a in e["agent_details"]] for e in events
            if e["type"] == "subagents-launch"]


async def test_full_run_produces_a_checked_report(services):
    final, events = await run()
    report = final["cited_report"]

    assert launches(events) == [["t1", "t2"]]
    assert "## References" in report and "[src:" not in report
    assert "made-up.example" not in report
    preview_only = next(line for line in report.splitlines() if f"{services.base}/page/5" in line)
    assert "page not read" in preview_only
    read = next(line for line in report.splitlines() if f"({services.base}/page/1)" in line)
    assert "page not read" not in read

    usage = final["usage"]
    assert usage["calls"] == len(services.requests)
    assert usage["prompt_tokens"] > 0 and usage["cost_usd"] > 0


async def test_report_writer_gets_facts_from_deep_inside_pages(services):
    await run()
    writer = services.prompts("markdown report for one subtask")[0]["messages"][1]["content"]
    # The fact sits about 5,000 characters into each page
    assert "DEEPFACT1" in writer and "DEEPFACT2" in writer


async def test_subagents_share_searches_and_pages(services):
    await run()
    assert services.page_hits[1] == 1
    assert services.search_hits["battery chemistry"] == 1


async def test_poor_first_pass_triggers_more_research(services):
    services.reflection_scores = [0.3]
    final, events = await run()
    # The model reused the id "t1" for its new subtask; it must still run
    assert launches(events) == [["t1", "t2"], ["t1_2"]]
    assert final["iteration_count"] == 2


async def test_good_first_pass_stops(services):
    services.reflection_scores = [0.95]
    _, events = await run()
    assert len(launches(events)) == 1


async def test_thin_report_is_redone_even_if_the_model_is_satisfied(services):
    services.reflection_scores = [0.95]
    services.thin_first_report = True
    _, events = await run()
    first, second = launches(events)
    assert len(second) == 1 and second[0] in first
    retry = services.prompts("Investigate one subtask")[-1]["messages"][1]["content"]
    assert "Already read" in retry


async def test_request_limits_override_the_depth_profile(services):
    services.reflection_scores = [0.1]
    _, events = await run(depth=3, max_iterations=1)
    assert len(launches(events)) == 1


async def test_language_follows_the_question(services):
    await run(user_query="哪种电池最好？")
    synthesis = services.prompts("senior research analyst")[0]["messages"][1]["content"]
    assert "Output language: Chinese" in synthesis


async def test_unreachable_search_fails_before_any_model_call(services):
    services.search_status = 403
    with pytest.raises(search.SearchUnavailableError, match="search.formats"):
        await run()
    assert services.requests == []


def test_server_streams_and_saves_a_run(services):
    from src.backend.server import app

    with TestClient(app) as client:
        response = client.post("/api/research/stream", json={"query": "Which?", "depth": 1})
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
        complete = events[-1]
        assert complete["type"] == "complete", complete
        saved = client.get(f"/api/research/{complete['run_id']}/report").json()

    assert "## References" in saved["content"]
    assert saved["status"] == "completed"
    assert json.loads(saved["usage"])["calls"] == len(services.requests)


def test_models_are_listed_live_and_can_be_picked_per_run(services):
    from src.backend.server import app

    with TestClient(app) as client:
        assert client.get("/api/models").json() == {"models": ["fake", "other"], "error": ""}
        assert client.get("/api/models?provider=nope").json()["error"]
        client.post("/api/research/stream", json={
            "query": "Which?", "depth": 1, "provider": "custom", "model": "other",
        })
    assert {r["model"] for r in services.requests} == {"other"}


def test_run_is_saved_without_a_client_reading_the_stream(services):
    from src.backend.server import app

    with TestClient(app) as client:
        run_id = client.post("/api/research", json={"query": "Which?", "depth": 1}).json()["run_id"]
        deadline = time.time() + 20
        while get_run_by_id(run_id)["status"] == "running" and time.time() < deadline:
            time.sleep(0.05)
    run_row = get_run_report(run_id)
    assert run_row["status"] == "completed" and run_row["report_path"]


def test_failed_run_reports_why(services):
    from src.backend.server import app

    services.search_status = 403
    with TestClient(app) as client:
        response = client.post("/api/research/stream", json={"query": "Which?"})
    last = json.loads(response.text.splitlines()[-2][6:])
    assert last["type"] == "error" and "SearXNG" in last["error"]


def test_failed_subtasks_report_the_cause(services):
    from src.backend.server import app

    services.fail_subagents = True
    with TestClient(app) as client:
        response = client.post("/api/research/stream", json={"query": "Which?", "depth": 1})
    last = json.loads(response.text.splitlines()[-2][6:])
    assert last["type"] == "error" and "key lacks access" in last["error"] and last["hint"]
