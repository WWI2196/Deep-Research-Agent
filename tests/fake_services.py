"""A local stand-in for the LLM provider, SearXNG and the web, served over real HTTP.

The scripted model follows the prompts' protocol the way a cooperative model would, so
a run through it exercises the whole pipeline without a key, a network or any cost.
"""

import json
import threading
import time
from collections import Counter
from contextlib import contextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

PAGE_COUNT = 6


class FakeServices:
    def __init__(self) -> None:
        self.base = ""
        self.requests: list[dict] = []
        self.page_hits: Counter = Counter()
        self.search_hits: Counter = Counter()
        self.reflection_scores = [0.9]
        self.thin_first_report = False
        self.search_status = 200
        self.fail_subagents = False
        self._reports_written = 0
        self._reflections = 0
        self.app = FastAPI()
        self._routes()

    # ── scripted model ──

    def _reply(self, system: str, messages: list[dict]) -> str:
        user = messages[-1]["content"]
        if "research strategist" in system:
            return self._plan(system, messages)
        if "independent subtasks" in system:
            return json.dumps({"subtasks": [
                {"id": f"t{i}", "title": f"Topic {i}", "objective": f"Learn about topic {i}",
                 "keywords": ["battery"], "boundaries": "none"} for i in (1, 2)
            ]})
        if "Principal Research Evaluator" in system:
            ids = range(user.count("ID: "))
            return json.dumps({"evaluations": [
                {"id": i, "normalized_score": 0.8, "full_text": i < 3} for i in ids
            ]})
        if "Investigate one subtask" in system:
            return self._research_step(messages)
        if "markdown report for one subtask" in system:
            return self._subtask_report(user)
        if "quality auditor" in system:
            score = self.reflection_scores[min(self._reflections, len(self.reflection_scores) - 1)]
            self._reflections += 1
            return json.dumps({"overall_score": score, "gaps": [{
                "gap_type": "new_subtask", "gap_detail": "Missing costs",
                "subtask": {"id": "t1", "title": "Costs", "objective": "Find costs"},
            }]})
        if "senior research analyst" in system:
            return self._final_report()
        if "deepening a thin section" in system:
            return f"Expanded. {'More detail follows. ' * 60}[src: {self.base}/page/1]"
        if "check a finished research report" in system:
            return "COMPLIANT"
        raise AssertionError(f"Unexpected prompt: {system[:120]}")

    def _plan(self, system: str, messages: list[dict]) -> str:
        plan = {
            "dimensions": [{"name": f"Dim {i}", "scope": "s", "keywords": ["battery"]}
                           for i in (1, 2)],
            "output_structure": ["Findings", "Conclusions"],
            "methodology": "Read primary sources",
            "requirements": {"core_objectives": ["compare"], "sub_questions": ["Which is best?"]},
        }
        if "search tools" not in system:
            return json.dumps(plan)
        if len(messages) == 2:
            return json.dumps({"thought": "look", "action": "searxng_search",
                               "action_input": {"queries": ["battery overview"]}})
        return json.dumps({"thought": "done", "final_answer": plan})

    def _research_step(self, messages: list[dict]) -> str:
        step = sum(m["role"] == "assistant" for m in messages)
        urls = [f"{self.base}/page/{i}" for i in range(1, 4)]
        actions = [
            ("searxng_search", {"queries": ["battery chemistry", "battery cost"]}),
            ("evaluate_sources", {}),
            ("fetch_fulltext", {"urls": urls}),
            ("submit_report", {"notes": "Sources agree."}),
        ]
        if "evaluate_sources" not in messages[0]["content"]:
            del actions[1]
        name, args = actions[min(step, len(actions) - 1)]
        return json.dumps({"thought": "next", "action": name, "action_input": args})

    def _subtask_report(self, user: str) -> str:
        self._reports_written += 1
        if self.thin_first_report and self._reports_written == 1:
            return f"# Thin\n\n{'Short. ' * 40}[src: {self.base}/page/1]"
        body = "\n\n".join(
            f"Finding {i}. {'Solid analysis of the evidence. ' * 20}[src: {self.base}/page/{i}]"
            for i in (1, 2, 3)
        )
        return f"# Report\n\n## Summary\n\n{body}"

    def _final_report(self) -> str:
        findings = "\n\n".join(
            f"Point {i} is well supported. {'It holds in most tests. ' * 20}"
            f"[src: {self.base}/page/{i}]" for i in (1, 2, 3)
        )
        return (
            f"# Batteries\n\n## Findings\n\n{findings}\n\nAn invented claim "
            "[src: https://made-up.example/x].\n\nFrom a preview only "
            f"[src: {self.base}/page/5].\n\n## Conclusions\n\nPick LFP "
            f"[src: {self.base}/page/1].\n\n<<END_OF_REPORT>>"
        )

    # ── HTTP ──

    def _routes(self) -> None:
        @self.app.post("/v1/chat/completions")
        async def completions(request: Request):
            body = await request.json()
            self.requests.append(body)
            messages = body["messages"]
            if self.fail_subagents and "research sub-agent" in messages[0]["content"]:
                return JSONResponse({"error": {"message": "key lacks access"}}, status_code=403)
            content = self._reply(messages[0]["content"], messages)
            prompt = sum(len(m["content"]) for m in messages) // 4
            return {
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": len(content) // 4,
                          "total_tokens": prompt + len(content) // 4},
            }

        @self.app.get("/v1/models")
        async def models():
            return {"object": "list", "data": [
                {"id": i, "object": "model", "created": 0, "owned_by": "x"}
                for i in ("models/fake", "other", "text-embedding-1", "fake-tts")
            ]}

        @self.app.get("/search")
        async def search(q: str):
            self.search_hits[q] += 1
            if self.search_status != 200:
                return JSONResponse({}, status_code=self.search_status)
            return {"results": [
                {"title": f"Battery page {i}", "url": f"{self.base}/page/{i}",
                 "content": f"battery overview chemistry cost {i}", "score": 1.0}
                for i in range(1, PAGE_COUNT + 1)
            ]}

        @self.app.get("/page/{number}")
        async def page(number: int):
            self.page_hits[number] += 1
            filler = "".join(f"<p>Filler paragraph {i} about nothing much. {'word ' * 40}</p>"
                             for i in range(20))
            return HTMLResponse(
                f"<html><body><article><h1>Battery page {number}</h1>{filler}"
                f"<p>DEEPFACT{number}: topic battery cells last 6000 cycles.</p>"
                f"{filler}</article></body></html>"
            )

    @contextmanager
    def running(self):
        server = uvicorn.Server(uvicorn.Config(self.app, port=0, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        try:
            yield self
        finally:
            server.should_exit = True
            thread.join(timeout=5)

    def prompts(self, marker: str) -> list[dict]:
        """Requests whose system prompt contains ``marker``."""
        return [r for r in self.requests if marker in r["messages"][0]["content"]]
