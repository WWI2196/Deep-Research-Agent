"""LangGraph state graph for the research pipeline — all async."""

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph

from . import llm
from . import search as search_mod
from .config import get_config
from .evidence import EvidenceStore, select_passages
from .helpers import (
    canonical_url,
    extract_json,
    format_requirements,
    needs_continuation,
    resolve_output_language,
)
from .llm import chat
from .models import DepthProfile, ResearchState, get_depth_profile
from .persistence import (
    persist_checkpoint,
    persist_run,
    persist_source,
    persist_subagent_report,
    update_run_status,
)
from .planning import assign_unique_ids, generate_research_plan, split_into_subtasks
from .prompts import REFLECTION
from .subagent import run_subagents_parallel
from .synthesis import add_citations, synthesize_report
from .tracing import current_phase, current_run_id, trace
from .usage import UsageMeter, current_usage

logger = logging.getLogger(__name__)

PHASE_WEIGHTS = {
    "init": 2, "plan": 8, "split": 5,
    "subagents": 58, "reflection": 5, "synthesize": 12, "cite": 8,
}
TOTAL_WEIGHT = sum(PHASE_WEIGHTS.values())


def _merge_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate by page (or document), preferring the copy that was read in full."""
    ranked = sorted(
        sources, key=lambda x: (bool(x.get("opened")), x.get("quality_score", 0)), reverse=True,
    )
    unique: dict[str, dict[str, Any]] = {}
    for src in ranked:
        url = src.get("url")
        if not url:
            continue
        if url.startswith(("file://", "doc://")):
            key = f"doc:{src.get('doc_id') or Path(url).stem}"
        else:
            key = canonical_url(url)
        unique.setdefault(key, src)
    return list(unique.values())


def _measure_reports(
    subtasks: list[dict[str, Any]], report_map: dict[str, str], profile: DepthProfile,
) -> tuple[list[str], dict[str, str]]:
    """Return one factual line per subtask, and {subtask_id: problem} for unusable reports."""
    facts: list[str] = []
    problems: dict[str, str] = {}
    for task in subtasks:
        report = report_map.get(task["id"])
        if report is None:
            facts.append(f"- {task['id']} ({task.get('title', '')}): FAILED, no report")
            continue
        citations = len(set(re.findall(r"\[src:\s*([^\]]+)\]", report)))
        facts.append(
            f"- {task['id']} ({task.get('title', '')}): {len(report)} characters, "
            f"{citations} distinct sources cited"
        )
        if len(report) < profile.min_report_chars or citations < profile.min_report_citations:
            problems[task["id"]] = (
                f"The first report was too thin ({len(report)} characters, {citations} sources). "
                "Find more sources and cover the objective in depth."
            )
    return facts, problems


async def build_and_run_graph(state: dict[str, Any], on_event, cancel_event=None) -> dict[str, Any]:
    """Build the LangGraph state machine and run it, emitting events along the way."""

    current_run_id.set(state.get("run_id", ""))
    cfg = get_config()
    usage = UsageMeter()
    current_usage.set(usage)
    if state.get("model"):
        llm.run_model.set((state.get("provider") or cfg.provider, state["model"]))
    provider, model = llm.resolve_model("coordinator")
    run_cache = search_mod.RunCache()  # searches and pages shared by the whole run
    evidence: dict[str, EvidenceStore] = {}  # by subtask, so a second pass builds on the first
    completed_weight = 0

    async def _check_cancelled() -> None:
        if cancel_event and cancel_event.is_set():
            raise asyncio.CancelledError(f"Research {state.get('run_id', '')} cancelled by user")

    async def _emit(evt: dict[str, Any]) -> None:
        evt.setdefault("run_id", state.get("run_id", ""))
        await on_event(evt)

    async def _init_node(s: ResearchState) -> ResearchState:
        current_phase.set("init")
        await _check_cancelled()
        nonlocal completed_weight
        s["run_id"] = s.get("run_id") or str(uuid.uuid4())
        current_run_id.set(s["run_id"])
        s["events"] = []
        s["errors"] = []
        s["subagent_reports"] = []
        s["sources"] = []
        s["completed_subtasks"] = []
        s["iteration_count"] = 0

        # Load depth profile and apply depth-specific settings
        depth = s.get("depth", 2)
        depth_profile = get_depth_profile(depth)
        s["depth_profile"] = depth_profile
        # Values set on the request win over the depth profile
        s["max_iterations"] = s.get("max_iterations") or depth_profile.max_iterations
        s["quality_threshold"] = s.get("quality_threshold") or depth_profile.quality_threshold

        s["research_complete"] = False
        s["memory"] = {}
        s["reflection_rounds"] = 0
        s["supplemented_subtasks"] = []
        s["context_compress_retries"] = (
            s.get("context_compress_retries") or cfg.context_compress_retries
        )
        s["keep_tool_results"] = s.get("keep_tool_results") or cfg.keep_tool_results
        s["document_collections"] = s.get("document_collections") or []
        s["output_language"] = resolve_output_language(
            s.get("output_language") or cfg.output_language, s["user_query"],
        )
        s["bench_format"] = s.get("bench_format", False)
        s["gap_instructions"] = []
        s["tool_call_history"] = []
        s["_subtask_report_map"] = {}
        s["current_quality_score"] = 0.0

        await trace("init", "node_enter", "Entering init node", {"run_id": s["run_id"], "query": s["user_query"], "depth": depth})
        await _emit({"type": "phase-update", "phase": "init",
               "message": f"Initialised (model: {model}, depth: {depth})"})
        await _emit({"type": "progress", "phase": "init", "percent": 0})
        completed_weight += PHASE_WEIGHTS["init"]
        await trace("init", "node_exit", "Init complete", {"model": model, "depth": depth})

        await asyncio.gather(
            persist_run(s["run_id"], s["user_query"], provider, model),
            persist_checkpoint(s["run_id"], "init", s),
        )

        # Find out now, not after paying for a plan, that web search cannot work
        try:
            await search_mod.check_search()
        except search_mod.SearchUnavailableError as exc:
            if not s["document_collections"]:
                raise
            await trace("init", "search_unavailable", str(exc), level="warning")
            await _emit({"type": "warning", "phase": "init",
                   "message": f"{exc} Continuing with your documents only."})
        return s

    async def _plan_node(s: ResearchState) -> ResearchState:
        current_phase.set("plan")
        nonlocal completed_weight
        await _check_cancelled()
        depth_profile: DepthProfile = s.get("depth_profile", get_depth_profile(2))
        await trace("plan", "node_enter", "Entering plan node", {"depth": s.get("depth", 2)})
        await _emit({"type": "phase-update", "phase": "plan", "message": "Generating research plan..."})
        plan = await generate_research_plan(
            s["user_query"],
            document_collections=s.get("document_collections") or None,
            depth_profile=depth_profile,
            cache=run_cache,
            output_language=s["output_language"],
        )
        s["research_plan"] = plan
        s["plan_methodology"] = plan.get("methodology", "")
        # Extract and save requirements from the plan
        requirements = plan.get("requirements", {})
        if not requirements:
            # Fallback: extract basic requirements from user query
            requirements = {
                "core_objectives": ["Research the given topic thoroughly"],
                "explicit_requirements": [],
                "scope_constraints": {"region": "", "time": "", "target": ""},
                "sub_questions": [s["user_query"]],
            }
        s["requirements"] = requirements
        dims = plan.get("dimensions", [])
        preview = json.dumps([d.get("name", "") for d in dims], ensure_ascii=False)
        await _emit({"type": "plan-generated",
               "plan_preview": preview,
               "plan_length": len(json.dumps(plan, ensure_ascii=False)),
               "dimensions": len(dims)})
        await trace("plan", "node_exit", "Plan generated", {"dimensions": len(dims), "plan_preview": preview[:200]})

        pct = _progress(completed_weight, PHASE_WEIGHTS["plan"])
        await _emit({"type": "progress", "phase": "plan", "percent": pct})
        completed_weight += PHASE_WEIGHTS["plan"]

        if depth_profile.checkpoint_frequency == "all":
            await persist_checkpoint(s["run_id"], "plan", s)
        return s

    async def _split_node(s: ResearchState) -> ResearchState:
        current_phase.set("split")
        nonlocal completed_weight
        await _check_cancelled()
        depth_profile: DepthProfile = s.get("depth_profile", get_depth_profile(2))
        await trace("split", "node_enter", "Entering split node", {"use_splitter": depth_profile.use_splitter})
        await _emit({"type": "phase-update", "phase": "split", "message": "Creating subtasks..."})
        try:
            s["subtasks"] = await split_into_subtasks(
                s["research_plan"],
                use_splitter=depth_profile.use_splitter,
                max_subagents=depth_profile.max_subagents,
                depth_profile=depth_profile,
            )
            await trace("split", "node_exit", "Subtasks created", {"count": len(s["subtasks"])})
        except Exception as e:
            logger.warning("Split failed, fallback: %s", e)
            await trace("split", "error", f"Split failed: {e}", level="warning")
            plan = s.get("research_plan", {})
            plan_text = json.dumps(plan, ensure_ascii=False)
            s["subtasks"] = [{
                "id": "main", "title": s["user_query"][:80],
                "description": plan_text[:500],
                "objective": s["user_query"],
                "output_format": "markdown",
                "dimension": "main",
                "keywords": plan.get("dimensions", [{}])[0].get("keywords", []) if plan.get("dimensions") else [],
                "source_types": "academic, official, news",
                "boundaries": "",
            }]
            await trace("split", "node_exit", "Subtasks fallback", {"count": len(s["subtasks"])})

        await _emit({"type": "subtasks-created", "count": len(s["subtasks"]),
               "subtasks": [{"id": t["id"], "title": t["title"],
                             "description": t.get("description", "")[:150],
                             "objective": t.get("objective", "")[:100]}
                            for t in s["subtasks"]]})

        pct = _progress(completed_weight, PHASE_WEIGHTS["split"])
        await _emit({"type": "progress", "phase": "split", "percent": pct})
        completed_weight += PHASE_WEIGHTS["split"]

        if depth_profile.checkpoint_frequency == "all":
            await persist_checkpoint(s["run_id"], "split", s)
        return s

    async def _subagents_node(s: ResearchState) -> ResearchState:
        current_phase.set("subagents")
        nonlocal completed_weight
        await _check_cancelled()
        depth_profile: DepthProfile = s.get("depth_profile", get_depth_profile(2))
        iteration = s.get("iteration_count", 0)
        completed = set(s.get("completed_subtasks", []))
        to_run = [t for t in s.get("subtasks", []) if t.get("id", "") not in completed]
        if not to_run:
            await trace("subagents", "node_exit", "No subagents to run")
            return s

        await trace("subagents", "node_enter", f"Running {len(to_run)} subagents (iteration {iteration + 1})", {"document_collections": s.get("document_collections", []), "depth": s.get("depth", 2)})
        await _emit({"type": "phase-update", "phase": "subagents",
               "message": f"Running {len(to_run)} subagents (iteration {iteration + 1})..."})
        await _emit({"type": "subagents-launch", "iteration": iteration + 1, "total_agents": len(to_run),
               "agent_details": [{"id": t["id"], "title": t["title"],
                                   "description": t.get("description", "")[:200]}
                                  for t in to_run]})

        results = await run_subagents_parallel(
            s["user_query"],
            to_run,
            requirements=s.get("requirements"),
            output_language=s["output_language"],
            cache=run_cache,
            evidence=evidence,
            document_collections=s.get("document_collections", []),
            gap_instructions=s.get("gap_instructions", []),
            depth_profile=depth_profile,
        )
        await _check_cancelled()
        s["errors"] = list(results["failed"].values())

        # Consume gap_instructions for completed subtasks
        completed_ids = {r["subtask_id"] for r in results.get("raw", [])}
        s["gap_instructions"] = [
            g for g in s.get("gap_instructions", [])
            if g.get("target_subtask_id") not in completed_ids
        ]

        # Accumulate tool_call_history from ReAct subagents
        for r in results.get("raw", []):
            if "tool_calls" in r:
                s.setdefault("tool_call_history", []).extend(r["tool_calls"])

        existing_sources = s.get("sources", [])
        # When reflection re-runs a subtask, replace its old report rather than
        # appending a duplicate. Use subtask_id as the precise key.
        new_raw = results.get("raw", [])
        report_map = s.get("_subtask_report_map", {})
        for r in new_raw:
            report_map[r["subtask_id"]] = r["report"]
        s["_subtask_report_map"] = report_map
        s["subagent_reports"] = list(report_map.values())
        new_completed = [r["subtask_id"] for r in new_raw]
        s["completed_subtasks"] = list(completed | set(new_completed))

        s["sources"] = _merge_sources(existing_sources + results["sources"])
        s["iteration_count"] = iteration + 1

        # Emit per-subagent events (sequential for SSE ordering), then persist in parallel
        persist_tasks = []
        for item in results.get("raw", []):
            await _emit({"type": "subagent-complete",
                   "subtask_id": item["subtask_id"],
                   "subtask_title": item.get("subtask_title", ""),
                   "report_length": len(item.get("report", "")),
                   "sources_count": len(item.get("sources", [])),
                   "evidence_count": item.get("evidence_count", 0)})

            persist_tasks.append(persist_subagent_report(
                s["run_id"], item["subtask_id"], item.get("report", ""),
                sources_count=len(item.get("sources", [])),
                evidence_count=item.get("evidence_count", 0),
            ))
            for src in item.get("sources", []):
                persist_tasks.append(persist_source(
                    s["run_id"], src.get("url", ""),
                    title=src.get("title", ""),
                    quality_score=src.get("quality_score", 0),
                    domain=src.get("domain", ""),
                    subtask_id=item["subtask_id"],
                ))
        await asyncio.gather(*persist_tasks)

        await trace("subagents", "node_exit", "Subagents complete", {"success": results.get("success_count", 0), "total": results.get("total_count", 0), "new_sources": len(results.get("sources", []))})
        # Split subagents weight across possible iterations to avoid jumping to 99%
        max_iter = max(s.get("max_iterations", 2), 1)
        subagent_weight = PHASE_WEIGHTS["subagents"] / max_iter
        pct = _progress(completed_weight, subagent_weight)
        await _emit({"type": "progress", "phase": "subagents", "percent": pct})
        completed_weight += subagent_weight

        if depth_profile.checkpoint_frequency == "all":
            await asyncio.gather(
                update_run_status(
                    s["run_id"], "running",
                    total_sources=len(s.get("sources", [])),
                    total_reports=len(s.get("subagent_reports", [])),
                    iterations=s.get("iteration_count", 0),
                ),
                persist_checkpoint(s["run_id"], f"subagents_{iteration}", s),
            )
        else:
            await update_run_status(
                s["run_id"], "running",
                total_sources=len(s.get("sources", [])),
                total_reports=len(s.get("subagent_reports", [])),
                iterations=s.get("iteration_count", 0),
            )
        return s

    async def _reflection_node(s: ResearchState) -> ResearchState:
        current_phase.set("reflection")
        nonlocal completed_weight
        await _check_cancelled()
        depth_profile: DepthProfile = s.get("depth_profile", get_depth_profile(2))
        iteration = s.get("iteration_count", 0)
        max_iter = s["max_iterations"]
        reports = s.get("subagent_reports", [])
        subtasks = s.get("subtasks", [])
        if iteration >= max_iter:
            await _emit({"type": "reflection-decision", "decision": "max-iterations-reached",
                   "iteration": iteration})
            await trace("reflection", "decision", "Max iterations reached",
                        {"iteration": iteration})
            s["research_complete"] = True
            await trace("reflection", "node_exit", "Reflection complete (max iterations)")
            return s

        await trace("reflection", "node_enter", f"Reflecting (iter {iteration}/{max_iter})")
        await _emit({"type": "phase-update", "phase": "reflection",
               "message": f"Reflecting (iter {iteration}/{max_iter})..."})

        try:
            report_map = s.get("_subtask_report_map", {})
            facts, problems = _measure_reports(subtasks, report_map, depth_profile)
            excerpt = depth_profile.max_input_chars // max(len(report_map), 1)
            titles = {t["id"]: t.get("title", "") for t in subtasks}
            review = "\n\n---\n\n".join(
                f"Subtask {sid} ({titles.get(sid, '')}):\n"
                + select_passages(text, s["user_query"], excerpt)
                for sid, text in report_map.items()
            )
            plan_dims = json.dumps(
                s.get("research_plan", {}).get("dimensions", []), ensure_ascii=False,
            )
            response = await chat(
                role="reflection",
                messages=[
                    {"role": "system", "content": REFLECTION},
                    {"role": "user", "content": (
                        f"User query: {s['user_query']}\n\n"
                        f"User requirements:\n{format_requirements(s.get('requirements'))}\n\n"
                        f"Plan dimensions: {plan_dims}\n\n"
                        f"Research approach: {s.get('plan_methodology', '')}\n\n"
                        f"Quality threshold: {s['quality_threshold']}\n\n"
                        "Measured facts:\n" + "\n".join(facts) + "\n\n"
                        f"Reports:\n{review}"
                    )},
                ],
            )
            try:
                payload = json.loads(extract_json(response), strict=False)
            except json.JSONDecodeError:
                logger.warning("Reflection returned invalid JSON; using measured facts only")
                payload = {}

            supplemented = set(s.get("supplemented_subtasks", []))
            completed = set(s.get("completed_subtasks", []))
            new_subtasks: list[dict[str, Any]] = []
            supplements: dict[str, dict[str, Any]] = {}

            previous_score = s.get("current_quality_score", 0.0)
            try:
                overall = float(payload.get("overall_score", previous_score))
            except (TypeError, ValueError):
                overall = previous_score
            if overall > 1:  # some models answer on a 0-10 scale
                overall = min(overall / 10, 1.0)
            s["current_quality_score"] = overall
            s["reflection_rounds"] = s.get("reflection_rounds", 0) + 1

            # Stop chasing the model's suggestions once the answer is good enough, or
            # once the last round of extra research hardly moved the score.
            good_enough = overall >= s["quality_threshold"]
            stalled = (
                s["reflection_rounds"] > 1
                and overall - previous_score < depth_profile.min_improvement_gate
            )
            gaps = payload.get("gaps") or []
            if good_enough or stalled or not isinstance(gaps, list):
                gaps = []
            for gap in gaps[:depth_profile.max_gaps]:
                if not isinstance(gap, dict):
                    continue
                target_id = str(gap.get("target_subtask_id") or "")
                subtask = gap.get("subtask") or {}
                if gap.get("gap_type") == "supplement_existing" and target_id in completed:
                    if target_id not in supplemented:
                        supplements[target_id] = {
                            "target_subtask_id": target_id,
                            "description": gap.get("gap_detail", ""),
                            "suggested_queries": gap.get("suggested_queries") or [],
                        }
                elif isinstance(subtask, dict) and subtask.get("title"):
                    new_subtasks.append({
                        **subtask, "objective": subtask.get("objective") or gap.get("gap_detail"),
                    })
            assign_unique_ids(new_subtasks, set(titles))

            # Thin reports are redone whatever score the model gave
            for sid, problem in problems.items():
                if sid not in supplemented:
                    supplements.setdefault(sid, {
                        "target_subtask_id": sid, "description": problem, "suggested_queries": [],
                    })
            # Failed subtasks were never completed, so another pass picks them up as they are
            failed_ids = [t["id"] for t in subtasks if t["id"] not in completed]

            new_gap_instructions = list(supplements.values())
            s["supplemented_subtasks"] = sorted(supplemented | set(supplements))
            s["completed_subtasks"] = [c for c in s["completed_subtasks"] if c not in supplements]
            s.setdefault("gap_instructions", []).extend(new_gap_instructions)

            if new_subtasks or new_gap_instructions or failed_ids:
                await _emit({"type": "reflection-decision", "decision": "gaps-found",
                       "new_subtask_count": len(new_subtasks),
                       "gap_instruction_count": len(new_gap_instructions),
                       "retried_subtask_count": len(failed_ids),
                       "new_subtasks": [{"id": t.get("id", ""), "title": t.get("title", "")}
                                        for t in new_subtasks],
                       "overall_score": overall,
                       "iteration": iteration})
                await trace("reflection", "decision", "Gaps found", {
                    "new_subtasks": len(new_subtasks),
                    "gap_instructions": len(new_gap_instructions),
                    "retried_subtasks": len(failed_ids),
                    "overall_score": overall,
                })
                s["subtasks"].extend(new_subtasks)
                s["research_complete"] = False
            else:
                await _emit({"type": "reflection-decision", "decision": "research-complete",
                       "iteration": iteration,
                       "total_reports": len(reports),
                       "total_sources": len(s.get("sources", [])),
                       "overall_score": overall})
                await trace("reflection", "decision", "Research complete", {"overall_score": overall, "total_reports": len(reports)})
                s["research_complete"] = True
        except Exception as e:
            logger.warning("Reflection failed: %s", e)
            await trace("reflection", "error", f"Reflection failed: {e}", level="warning")
            s["research_complete"] = True

        pct = _progress(completed_weight, PHASE_WEIGHTS["reflection"])
        await _emit({"type": "progress", "phase": "reflection", "percent": pct})
        completed_weight += PHASE_WEIGHTS["reflection"]
        await trace("reflection", "node_exit", "Reflection complete")

        if depth_profile.checkpoint_frequency == "all":
            await asyncio.gather(
                update_run_status(
                    s["run_id"], "running",
                    total_sources=len(s.get("sources", [])),
                    total_reports=len(s.get("subagent_reports", [])),
                    iterations=s.get("iteration_count", 0),
                ),
                persist_checkpoint(s["run_id"], "reflection", s),
            )
        else:
            await update_run_status(
                s["run_id"], "running",
                total_sources=len(s.get("sources", [])),
                total_reports=len(s.get("subagent_reports", [])),
                iterations=s.get("iteration_count", 0),
            )
        return s

    async def _synthesize_node(s: ResearchState) -> ResearchState:
        current_phase.set("synthesize")
        nonlocal completed_weight
        await _check_cancelled()
        depth_profile: DepthProfile = s.get("depth_profile", get_depth_profile(2))
        report_count = len(s.get("subagent_reports", []))
        await trace("synthesize", "node_enter", f"Synthesizing {report_count} reports", {"report_count": report_count})
        await _emit({"type": "phase-update", "phase": "synthesize",
               "message": f"Synthesizing {report_count} reports..."})

        plan = s.get("research_plan", {})
        plan_text = json.dumps(plan, ensure_ascii=False)
        max_retries = s.get("context_compress_retries", cfg.context_compress_retries)

        async def _synth_progress(done: int, total: int) -> None:
            await _emit({"type": "phase-update", "phase": "synthesize",
                   "message": f"Synthesizing reports... (deepening {done}/{total})"})

        if not s["subagent_reports"] and s["errors"]:
            raise RuntimeError(f"Every research subtask failed. {s['errors'][0]}")

        s["report"] = ""
        for attempt in range(max_retries + 1):
            draft = await synthesize_report(
                s["user_query"], plan_text, s["subagent_reports"],
                output_language=s["output_language"],
                cancel_event=cancel_event,
                on_progress=_synth_progress,
                requirements=s.get("requirements"),
                depth_profile=depth_profile,
            )
            if len(draft) > len(s["report"]):
                s["report"] = draft
            if not needs_continuation(draft):
                break
            await trace("synthesize", "truncated", "Report still cut off after continuation",
                        {"attempt": attempt + 1}, level="warning")

        await _emit({"type": "report-draft", "content": s["report"][:1000],
               "report_length": len(s["report"])})
        await trace("synthesize", "node_exit", "Synthesis complete", {"report_length": len(s["report"])})

        pct = _progress(completed_weight, PHASE_WEIGHTS["synthesize"])
        await _emit({"type": "progress", "phase": "synthesize", "percent": pct})
        completed_weight += PHASE_WEIGHTS["synthesize"]

        if depth_profile.checkpoint_frequency == "all":
            await persist_checkpoint(s["run_id"], "synthesis", s)
        return s

    async def _citation_node(s: ResearchState) -> ResearchState:
        current_phase.set("cite")
        nonlocal completed_weight
        await _check_cancelled()
        depth_profile: DepthProfile = s.get("depth_profile", get_depth_profile(2))
        source_count = len(s.get("sources", []))
        await trace("cite", "node_enter", f"Adding citations from {source_count} sources", {"source_count": source_count})
        await _emit({"type": "phase-update", "phase": "cite",
               "message": f"Adding citations from {source_count} sources..."})

        s["cited_report"], stats = add_citations(
            s["report"], s.get("sources", []),
            bench_format=s.get("bench_format", False),
        )
        s["usage"] = usage.to_dict()
        await _emit({"type": "citations-added",
               "cited_report_length": len(s["cited_report"]),
               "sources_cited": stats["cited"],
               "sources_opened": stats["opened"],
               "citations_removed": len(stats["removed_unknown"])})
        await trace("cite", "node_exit", "Citations added", {
            **stats, "cited_report_length": len(s["cited_report"]), "usage": s["usage"],
        })

        pct = _progress(completed_weight, PHASE_WEIGHTS["cite"])
        await _emit({"type": "progress", "phase": "cite", "percent": pct})
        completed_weight += PHASE_WEIGHTS["cite"]

        if depth_profile.checkpoint_frequency == "all":
            await persist_checkpoint(s["run_id"], "citation", s)
        return s

    def _should_continue(s: ResearchState) -> str:
        return "synthesize" if s.get("research_complete", False) else "subagents"

    # Build graph — 7 nodes
    graph = StateGraph(ResearchState)
    graph.add_node("init", _init_node)
    graph.add_node("plan", _plan_node)
    graph.add_node("split", _split_node)
    graph.add_node("subagents", _subagents_node)
    graph.add_node("reflection", _reflection_node)
    graph.add_node("synthesize", _synthesize_node)
    graph.add_node("cite", _citation_node)

    graph.set_entry_point("init")
    graph.add_edge("init", "plan")
    graph.add_edge("plan", "split")
    graph.add_edge("split", "subagents")
    graph.add_edge("subagents", "reflection")
    graph.add_conditional_edges("reflection", _should_continue, {
        "synthesize": "synthesize", "subagents": "subagents",
    })
    graph.add_edge("synthesize", "cite")
    graph.add_edge("cite", END)

    compiled = graph.compile()
    return await compiled.ainvoke(state)


def _progress(completed: int, current_weight: float, partial: float = 1.0) -> int:
    w = current_weight * partial
    return min(99, int((completed + w) / TOTAL_WEIGHT * 100))
