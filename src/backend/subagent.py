"""Subagent orchestration: each subtask gets its own ReAct agent and evidence store."""

import asyncio
import logging
from typing import Any

from .evidence import EvidenceStore
from .helpers import format_requirements
from .llm import chat
from .models import DepthProfile, get_depth_profile
from .prompts import SUBAGENT_REACT_SYSTEM
from .react_agent import run_react_agent
from .search import RunCache
from .tools import build_research_tools
from .tracing import trace

logger = logging.getLogger(__name__)


def _gap_text(gap_instruction: dict[str, Any] | None) -> str:
    if not gap_instruction:
        return ""
    queries = gap_instruction.get("suggested_queries") or []
    text = str(gap_instruction.get("description", ""))
    return f"{text} Suggested queries: {'; '.join(map(str, queries))}" if queries else text


async def run_subagent(
    user_query: str,
    subtask: dict[str, Any],
    requirements: dict[str, Any] | None = None,
    output_language: str = "English",
    cache: RunCache | None = None,
    store: EvidenceStore | None = None,
    document_collections: list[str] | None = None,
    gap_instruction: dict[str, Any] | None = None,
    depth_profile: DepthProfile | None = None,
) -> dict[str, Any]:
    """Research one subtask. Raises if no report could be produced."""
    profile = depth_profile or get_depth_profile(2)
    sid = subtask["id"]
    title = subtask.get("title", "Untitled")
    gap = _gap_text(gap_instruction)
    requirements_text = format_requirements(requirements)
    store = EvidenceStore() if store is None else store
    already_read = [s.url for s in store.all() if s.opened]
    tools = build_research_tools(
        store=store,
        subtask=subtask,
        user_query=user_query,
        requirements=requirements_text,
        output_language=output_language,
        cache=cache or RunCache(),
        depth_profile=profile,
        document_collections=document_collections,
        gap=gap,
    )

    prompt = [
        f"Global query: {user_query}",
        f"User requirements:\n{requirements_text}" if requirements_text else "",
        f"Your subtask: {title}",
        f"Objective: {subtask.get('objective', '')}",
        f"Description: {subtask.get('description', '')}",
        f"Suggested keywords: {', '.join(map(str, subtask.get('keywords') or []))}",
        f"Preferred source types: {subtask.get('source_types', '')}",
        f"Out of scope: {subtask.get('boundaries', '')}",
        f"This is a second pass. Close this gap: {gap}" if gap else "",
        "Already read and kept from before:\n" + "\n".join(already_read) if already_read else "",
    ]
    await trace("subagents", "react_start", f"Starting ReAct subagent {sid}", {
        "subtask_id": sid, "has_gap_instruction": bool(gap),
    }, level="debug")

    result = await run_react_agent(
        system_prompt=SUBAGENT_REACT_SYSTEM,
        user_prompt="\n\n".join(filter(None, prompt)),
        tools=tools,
        chat_fn=chat,
        max_steps=profile.react_max_steps,
        temperature=0.3,
        subtask_id=sid,
        depth_profile=profile,
        terminal_tool="submit_report",
    )
    report = result["final_answer"]
    if not report:
        raise RuntimeError(result.get("error") or "Subagent produced no report")

    sources = store.to_sources()
    await trace("subagents", "react_end", f"ReAct subagent {sid} complete", {
        "subtask_id": sid,
        "report_length": len(report),
        "steps_taken": result["steps_taken"],
        "sources_count": len(sources),
        "opened_count": sum(s["opened"] for s in sources),
    })
    return {
        "subtask_id": sid,
        "subtask_title": title,
        "report": report,
        "sources": sources,
        "evidence_count": sum(s["opened"] for s in sources),
        "tool_calls": result["tool_calls"],
    }


async def run_subagents_parallel(
    user_query: str,
    subtasks: list[dict[str, Any]],
    requirements: dict[str, Any] | None = None,
    output_language: str = "English",
    cache: RunCache | None = None,
    evidence: dict[str, EvidenceStore] | None = None,
    document_collections: list[str] | None = None,
    gap_instructions: list[dict[str, Any]] | None = None,
    depth_profile: DepthProfile | None = None,
) -> dict[str, Any]:
    """Run subtasks concurrently, up to the profile's limit.

    ``evidence`` keeps each subtask's sources between calls.
    Returns the successful results under "raw" and {subtask_id: reason} under "failed".
    """
    profile = depth_profile or get_depth_profile(2)
    cache = cache or RunCache()
    evidence = {} if evidence is None else evidence
    gaps = {g.get("target_subtask_id"): g for g in gap_instructions or []}
    slots = asyncio.Semaphore(profile.subagent_concurrency)

    async def _run(subtask: dict[str, Any]) -> dict[str, Any]:
        async with slots:
            return await run_subagent(
                user_query,
                subtask,
                requirements=requirements,
                output_language=output_language,
                cache=cache,
                store=evidence.setdefault(subtask["id"], EvidenceStore()),
                document_collections=document_collections,
                gap_instruction=gaps.get(subtask["id"]),
                depth_profile=profile,
            )

    results = await asyncio.gather(*map(_run, subtasks), return_exceptions=True)

    successful: list[dict[str, Any]] = []
    failed: dict[str, str] = {}
    for subtask, result in zip(subtasks, results):
        if isinstance(result, Exception):
            failed[subtask["id"]] = str(result)
            logger.warning("Subagent %s failed: %s", subtask["id"], result)
            await trace(
                "subagents", "subagent_failed", f"Subagent {subtask['id']} failed: {result}",
                {"subtask_id": subtask["id"]}, level="warning",
            )
        elif isinstance(result, BaseException):
            raise result
        else:
            successful.append(result)

    return {
        "raw": successful,
        "sources": [s for r in successful for s in r["sources"]],
        "failed": failed,
        "success_count": len(successful),
        "total_count": len(subtasks),
    }
