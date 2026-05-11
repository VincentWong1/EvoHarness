"""Skill-agnostic case runner.

Orchestrates router → harness graph → adapter.extract_pred. The adapter owns
the domain-specific bits (tool instantiation, pred extraction); this module
owns the orchestration shape that's identical across skills.

Output schema (always present, see HarnessOutput in optimizer/adapter.py):
    {
        # Adapter-extracted fields (varies by skill — recall_fields[1],
        # accuracy_fields[1], etc.)
        ...

        # Framework-attached fields (every pred has these):
        "tool_call_count":      int,
        "tool_call_trace":      list[dict],
        "final_reply":          str,
        "routed_skill":         str | None,
        "routing_failure_mode": str | None,
        "wall_ms":              int,
    }

`wall_ms` measures the whole answer-generation path (router + graph +
optional dspy program), excluding caller-side asyncio plumbing. Routing
short-circuit: if router picks a non-expected skill, the graph is NOT run
and the pred carries `routing_failure_mode` populated, with `wall_ms` set
to the router-only time so cheap mis-routes show as cheap.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any

import dspy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from self_deep_agents.contracts.routing_taxonomy import RoutingFailureMode
from self_deep_agents.harness.graph.builder import build_graph
from self_deep_agents.harness.prompts.manager import PromptManager
from self_deep_agents.harness.router.skill_router import SkillCandidate, SkillRouter
from self_deep_agents.harness.tools.registry import ToolRegistry
from self_deep_agents.optimizer.adapter import HarnessOutput, SkillAdapter

logger = logging.getLogger(__name__)


def _router_with_overridden_description(
    router: SkillRouter,
    *,
    target_skill: str,
    new_description: str,
) -> SkillRouter:
    """Return a new SkillRouter with `target_skill`'s description replaced.

    Frozen `SkillCandidate` + immutable router by design — caller's router
    is never mutated. Used so MIPROv2 can evaluate "this candidate's
    description string" against routing without writing to disk.
    """
    new_cands: list[SkillCandidate] = []
    matched = False
    for c in router.candidates:
        if c.name == target_skill:
            new_cands.append(replace(c, description=new_description))
            matched = True
        else:
            new_cands.append(c)
    if not matched:
        raise ValueError(
            f"target_skill={target_skill!r} not found in router candidates: "
            f"{[c.name for c in router.candidates]}"
        )
    return SkillRouter(new_cands)


def _empty_pred_for_routing_failure(
    *,
    adapter: SkillAdapter,
    routed_skill: str | None,
    routing_failure_mode: RoutingFailureMode | None,
    wall_ms: int = 0,
) -> dict[str, Any]:
    """Build a pred for routing-short-circuited cases — no tool calls, no work.

    Asks the adapter what an "empty" pred looks like by feeding it an empty
    HarnessOutput; this preserves whatever default-shape the adapter wants
    (e.g. inventory_patrol returns `queried_skus=[]`, `queried_inventory={}`).
    """
    empty_out = HarnessOutput(
        tool_call_trace=[],
        final_reply="",
        routed_skill=routed_skill,
        routing_failure_mode=routing_failure_mode.value if routing_failure_mode else None,
        tool_call_count=0,
        wall_ms=float(wall_ms),
    )
    pred = dict(adapter.extract_pred(empty_out))
    pred.update(
        {
            "tool_call_count": 0,
            "tool_call_trace": [],
            "final_reply": "",
            "routed_skill": routed_skill,
            "routing_failure_mode": (
                routing_failure_mode.value if routing_failure_mode else None
            ),
            "wall_ms": wall_ms,
        }
    )
    return pred


async def run_case(
    *,
    adapter: SkillAdapter,
    skill_md_text: str,
    case: dict[str, Any],
    llm: BaseChatModel,
    router: SkillRouter | None = None,
    expected_skill: str | None = None,
    program: dspy.Module | None = None,
    program_description: str | None = None,
) -> dict[str, Any]:
    """Run one case end-to-end. Skill-agnostic — domain bits delegated to adapter.

    Args:
        adapter: SkillAdapter providing domain hooks (extract_inputs, harness_tools,
            extract_pred). Identifies the skill via `adapter.name`.
        skill_md_text: Candidate SKILL.md body to score. Used as system prompt
            iff routing succeeds (or if router is None — legacy path).
        case: One eval-set row. Must satisfy `adapter.extract_inputs(case)` and
            `adapter.harness_tools(case)` contracts. Optional: `expected_skill`
            (str — falls back to function arg, then `adapter.name`).
        llm: Chat model. FakeChatModel for tests, real LLM for baselines.
        router: Optional pre-execution skill router. Routing failure → graph
            skipped, pred carries `routing_failure_mode`.
        expected_skill: Frontmatter `name` of the target. Defaults to
            `case["expected_skill"]` if present, else None. When None, the
            router is invoked but no `routing_failure_mode` is tagged — i.e.
            "router-agnostic case" semantics, matching the legacy
            inventory_patrol_runner. Pass an explicit string to enable
            routing-failure detection (the typical baseline path).
        program: Optional dspy.Module composed POST-harness — the harness
            provides tool_call_trace + routing; the program provides the
            structured pred fields that MIPROv2 optimizes (overrides the
            adapter's harness-derived recall/accuracy fields). Caller MUST
            `dspy.configure(lm=...)` before calling (RuntimeError otherwise).
        program_description: When `router` and `program` are both set, replaces
            the target skill's description in a fresh router copy. Lets the
            optimizer evaluate "this candidate's description" without disk IO.

    Returns:
        pred dict with framework keys + adapter-extracted keys. Always safe to
        feed to `metrics.framework.training_metric(pred, gold, adapter)`.
    """
    if program is not None and dspy.settings.lm is None:
        raise RuntimeError(
            "run_case(program=...) requires dspy.configure(lm=...) before invocation; "
            "otherwise the program would run against a different LLM than the "
            "harness, breaking the diff comparability invariant."
        )

    t0 = time.perf_counter()

    case_expected = case.get("expected_skill")
    if expected_skill is None and isinstance(case_expected, str):
        expected_skill = case_expected
    # Don't auto-default to adapter.name here — the legacy inventory_patrol
    # runner kept it None when the case lacked the field, which the router
    # interprets as "router-agnostic case, don't tag a failure_mode". Forcing
    # adapter.name would convert legitimate no-routing-target cases (e.g. unit
    # test fixtures, router-agnostic eval sets) into spurious
    # routing_no_match buckets.

    effective_router = router
    if router is not None and program_description is not None and expected_skill:
        effective_router = _router_with_overridden_description(
            router,
            target_skill=expected_skill,
            new_description=program_description,
        )

    routed_skill: str | None = None
    if effective_router is not None:
        user_query_for_routing = _user_query_from_inputs(adapter.extract_inputs(case))
        decision = await effective_router.route(
            user_query=user_query_for_routing,
            llm=llm,
            expected_skill=expected_skill,
        )
        routed_skill = decision.selected_name
        if decision.failure_mode is not None:
            return _empty_pred_for_routing_failure(
                adapter=adapter,
                routed_skill=routed_skill,
                routing_failure_mode=decision.failure_mode,
                wall_ms=int((time.perf_counter() - t0) * 1000),
            )
        if decision.selected_name is not None:
            skill_md_text = effective_router.get_skill_text(decision.selected_name)

    tools = adapter.harness_tools(case)
    registry = ToolRegistry(tools) if tools else ToolRegistry([])

    pm = PromptManager()
    pm.set_inline("system", skill_md_text)
    pm.set_inline("planner", "")

    try:
        bound_llm = llm.bind_tools(registry.as_list()) if tools else llm
    except (NotImplementedError, AttributeError):
        bound_llm = llm
    graph = build_graph(bound_llm, pm, tool_registry=registry).compile()

    inputs = adapter.extract_inputs(case)
    user_query = _user_query_from_inputs(inputs)
    initial_state = {
        "messages": [HumanMessage(content=user_query)],
        "plan": None,
        "current_step": 0,
        "tool_results": [],
        "verification_result": None,
        "metadata": {"case_id": case.get("case_id")},
    }
    result = await graph.ainvoke(initial_state)

    tool_results = list(result.get("tool_results") or [])
    final_reply = ""
    for msg in reversed(result.get("messages") or []):
        if getattr(msg, "type", "") == "ai" and isinstance(getattr(msg, "content", None), str):
            final_reply = msg.content
            break

    wall_so_far = (time.perf_counter() - t0) * 1000
    harness_out = HarnessOutput(
        tool_call_trace=tool_results,
        final_reply=final_reply,
        routed_skill=routed_skill,
        routing_failure_mode=None,
        tool_call_count=len(tool_results),
        wall_ms=wall_so_far,
        case_id=case.get("case_id"),
    )
    pred = dict(adapter.extract_pred(harness_out))
    pred.setdefault("tool_call_count", len(tool_results))
    pred.setdefault("tool_call_trace", tool_results)
    pred.setdefault("final_reply", final_reply)
    pred["routed_skill"] = routed_skill
    pred["routing_failure_mode"] = None

    if program is not None:
        # POST-harness composition: harness gives trace + routing; program
        # gives the structured pred fields the optimizer optimizes. The
        # adapter's recall/accuracy pred field names tell us which keys to
        # override from the program output.
        prog_pred = program(**inputs)
        _, recall_pred_field = adapter.recall_fields()
        _, accuracy_pred_field = adapter.accuracy_fields()
        if hasattr(prog_pred, recall_pred_field):
            pred[recall_pred_field] = _coerce_list(getattr(prog_pred, recall_pred_field))
        if hasattr(prog_pred, accuracy_pred_field):
            pred[accuracy_pred_field] = _coerce_dict(getattr(prog_pred, accuracy_pred_field))
        if hasattr(prog_pred, "alerts"):
            pred["alerts"] = list(getattr(prog_pred, "alerts") or [])

    pred["wall_ms"] = int((time.perf_counter() - t0) * 1000)
    return pred


def _user_query_from_inputs(inputs: dict[str, Any]) -> str:
    """Pull the human-language query out of adapter.extract_inputs() output.

    Convention: adapters expose the user-facing prompt under `user_query`.
    Falls back to empty string if the adapter doesn't emit it (the harness
    will still run; the model just sees no human turn).
    """
    q = inputs.get("user_query")
    return q if isinstance(q, str) else ""


def _coerce_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return list(value)


def _coerce_dict(value: Any) -> dict[Any, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return dict(value)


__all__ = ["run_case"]
