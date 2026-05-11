"""Skill runner for inventory_patrol — feeds a candidate SKILL.md through the
LangGraph harness with the bash-shaped napos-cli mock, then extracts a `pred`
dict for metric scoring.

Output schema (must stay aligned with optimizer/metrics/inventory_patrol.py):
    {
        "queried_skus":         list[str],
        "queried_inventory":    dict[str, int | None],
        "tool_call_count":      int,
        "tool_call_trace":      list[dict],
        "final_reply":          str,
        "routed_skill":         str | None,    # router output; None if router skipped
        "routing_failure_mode": str | None,    # RoutingFailureMode value or None
        "wall_ms":              int,           # answer-generation wall time
                                               # (router + harness + program)
    }

`wall_ms` covers the whole answer-generation path from inside this function
(router decision, harness graph invocation, optional dspy.Module call). It
intentionally does NOT include caller-side overhead like asyncio.wait_for
plumbing, because the metric is supposed to reward shorter prompts / smarter
plans — not test-harness wall time. If the runner short-circuits via routing,
`wall_ms` still records the router-only time so cheap mis-routes show up as
genuinely cheap.

Layer-2 fidelity caveat (see data/inventory_patrol/mock_fidelity_report.md):
the mock returns simplified payloads, so `queried_inventory` is parsed from
those simplified shapes — the runner cannot pretend it understands real
napos-cli envelopes. This is intentional: the runner faithfully reflects what
the mock can produce, and the metric absolute values inherit the layer-2 gap.

Routing short-circuit: if a `SkillRouter` is passed and the router picks a
non-expected skill (or no skill at all), the runner does NOT execute the
graph — it returns an empty pred with `routing_failure_mode` populated.
Rationale: in production Claude Code would have loaded a different SKILL.md
(or none), so any tool-call trace from the wrong skill would be unrelated
to the inventory_patrol pipeline being scored.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import time
from dataclasses import replace
from typing import Any

import dspy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from self_deep_agents.contracts.failure_taxonomy import FailureMode
from self_deep_agents.contracts.routing_taxonomy import RoutingFailureMode
from self_deep_agents.harness.graph.builder import build_graph
from self_deep_agents.harness.prompts.manager import PromptManager
from self_deep_agents.harness.router.skill_router import SkillCandidate, SkillRouter
from self_deep_agents.harness.tools.openclaw_cli_mock import OpenClawCliMock
from self_deep_agents.harness.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


_GROUP_LIST_GID_RE = re.compile(r"--group-id\s+(\S+)")


def _parse_command(call: dict[str, Any]) -> str:
    """Extract the bash `command` arg from a tool_results record."""
    args = call.get("arguments") or {}
    if isinstance(args, dict):
        cmd = args.get("command", "")
        return cmd if isinstance(cmd, str) else ""
    return ""


def _safe_json_loads(payload: str) -> Any:
    if not isinstance(payload, str):
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def _extract_pred(tool_results: list[dict[str, Any]], final_reply: str) -> dict[str, Any]:
    """Walk tool_results and assemble what the agent actually queried.

    `queried_skus` = SKUs surfaced by any successful `group list` call (set,
        deduped). Failed calls do NOT contribute — the agent observably failed
        to retrieve them, so they're recall misses.
    `queried_inventory` = per-SKU stock from the LATEST successful call for
        that SKU (later calls override earlier ones; matches what a downstream
        prompt would believe).
    """
    queried_skus: list[str] = []
    seen_skus: set[str] = set()
    queried_inventory: dict[str, int | None] = {}

    for call in tool_results:
        if call.get("error"):
            continue
        cmd = _parse_command(call)
        if "shop-commodity group list" not in cmd:
            continue
        payload = _safe_json_loads(call.get("output") or "")
        if not isinstance(payload, list):
            continue
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            name = entry.get("skuName")
            if not isinstance(name, str):
                continue
            if name not in seen_skus:
                queried_skus.append(name)
                seen_skus.add(name)
            queried_inventory[name] = entry.get("stock")

    return {
        "queried_skus": queried_skus,
        "queried_inventory": queried_inventory,
        "tool_call_count": len(tool_results),
        "tool_call_trace": tool_results,
        "final_reply": final_reply,
    }


def _router_with_overridden_description(
    router: SkillRouter,
    *,
    target_skill: str,
    new_description: str,
) -> SkillRouter:
    """Return a new SkillRouter where `target_skill`'s description is replaced.

    Why a fresh router: SkillCandidate is frozen, and we don't want to mutate
    the caller's router (E3 reuses the same router across 55 candidates × N
    cases). `dataclasses.replace` builds a new candidate, the rest pass through.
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


def _empty_pred(
    *,
    routed_skill: str | None,
    routing_failure_mode: RoutingFailureMode | None,
    final_reply: str = "",
    wall_ms: int = 0,
) -> dict[str, Any]:
    """pred for routing-short-circuited cases — no tool calls, no SKUs.

    `wall_ms` defaults to 0 for legacy callers (and when `_empty_pred` is used
    in test fixtures), but the live `run_case` path always passes the measured
    router-only wall time so cheap misroutes show as cheap in the metric.
    """
    return {
        "queried_skus": [],
        "queried_inventory": {},
        "tool_call_count": 0,
        "tool_call_trace": [],
        "final_reply": final_reply,
        "routed_skill": routed_skill,
        "routing_failure_mode": routing_failure_mode.value if routing_failure_mode else None,
        "wall_ms": wall_ms,
    }


async def run_case(
    *,
    skill_md_text: str,
    case: dict[str, Any],
    llm: BaseChatModel,
    router: SkillRouter | None = None,
    expected_skill: str | None = None,
    program: dspy.Module | None = None,
    program_description: str | None = None,
) -> dict[str, Any]:
    """Run a single eval-set case end-to-end through the graph + mock.

    Args:
        skill_md_text: The candidate SKILL.md for the *target* skill (the one
            we're scoring). Used as the system prompt iff routing succeeds —
            i.e. the router picks `expected_skill`. If router is None this is
            jammed in unconditionally (legacy no-router path, kept so the unit
            tests don't have to mock a router).
        case: One row from eval_set.synthetic.jsonl. Must contain
            `context.user_query` and `context.merchant_state`. Optional:
            `context.injected_cli_failure` (FailureMode value),
            `expected_skill` (str — falls back to the function arg).
        llm: The chat model. For tests, pass a FakeChatModel; for baselines,
            pass the real LLM bound by `_create_llm`.
        router: Optional pre-execution skill router. When provided, the runner
            calls `router.route(...)` first; on routing failure (wrong skill /
            no match) the graph is NOT executed and the pred carries
            `routing_failure_mode` instead.
        expected_skill: Frontmatter `name` of the skill we expect the router
            to pick. Defaults to `case["expected_skill"]` if present.
        program: Optional `dspy.Module` (typically `InventoryPatrolSkillProgram`).
            When set, the runner runs the LangGraph harness (for tool-call
            trace + routing) and ALSO calls the program POST-harness, then
            overrides `pred.queried_skus / queried_inventory / alerts` with
            the program's structured prediction. `tool_call_count /
            tool_call_trace / final_reply / routed_skill / routing_failure_mode`
            still come from the harness — that's the "POST-harness composition"
            mode from plan §E2. Caller MUST `dspy.configure(lm=...)` before
            calling, or this raises RuntimeError (we won't silently use the
            wrong LLM for program inference).
        program_description: When `router` is provided AND `program` is
            provided, this string replaces `inventory_patrol`'s description
            in a fresh SkillRouter copy (the caller's router is not mutated).
            Lets MIPROv2 evaluate "this candidate's description" against
            routing without touching disk.

    Returns:
        pred dict (see module docstring). Always includes `routed_skill` and
        `routing_failure_mode` keys (both None when router is None). When
        `program` is set, also adds `alerts` (list[dict]).
    """
    if program is not None:
        if dspy.settings.lm is None:
            raise RuntimeError(
                "run_case(program=...) requires `dspy.configure(lm=...)` to be "
                "active before invocation; otherwise the program would run "
                "against a different LLM than the harness, breaking the diff "
                "comparability invariant. Configure once at the optimization "
                "script entrypoint."
            )

    t0 = time.perf_counter()
    ctx = case.get("context") or {}
    user_query: str = ctx.get("user_query") or ""
    merchant_state: dict[str, Any] = ctx.get("merchant_state") or {}
    injected = ctx.get("injected_cli_failure")
    failure: FailureMode | None
    if injected is None:
        failure = None
    elif isinstance(injected, FailureMode):
        failure = injected
    else:
        failure = FailureMode(injected)

    case_expected = case.get("expected_skill")
    if expected_skill is None and isinstance(case_expected, str):
        expected_skill = case_expected

    effective_router = router
    if router is not None and program_description is not None and expected_skill:
        effective_router = _router_with_overridden_description(
            router,
            target_skill=expected_skill,
            new_description=program_description,
        )

    routed_skill: str | None = None
    if effective_router is not None:
        decision = await effective_router.route(
            user_query=user_query,
            llm=llm,
            expected_skill=expected_skill,
        )
        routed_skill = decision.selected_name
        if decision.failure_mode is not None:
            # Wrong-skill / no-match: do NOT run the graph. Production Claude
            # Code would have loaded a different SKILL.md (or none), so any
            # tool-call trace we synthesize here would be unrelated noise.
            return _empty_pred(
                routed_skill=routed_skill,
                routing_failure_mode=decision.failure_mode,
                wall_ms=int((time.perf_counter() - t0) * 1000),
            )
        # Routing succeeded → use the candidate's body as the system prompt.
        # Prefer the router's resolved path so we evaluate exactly what was
        # picked, not a stale `skill_md_text` from the caller.
        if decision.selected_name is not None:
            skill_md_text = effective_router.get_skill_text(decision.selected_name)

    mock = OpenClawCliMock(merchant_state=merchant_state, injected_failure=failure)
    registry = ToolRegistry([mock.as_tool()])

    pm = PromptManager()
    pm.set_inline("system", skill_md_text)
    # Ensure the planner prompt isn't fighting the SKILL.md instructions.
    pm.set_inline("planner", "")

    # Real chat models implement bind_tools; FakeChatModel raises NotImplementedError.
    # In tests we already script tool_calls onto the AIMessage stream, so falling
    # back to the raw llm is correct.
    try:
        bound_llm = llm.bind_tools(registry.as_list())
    except (NotImplementedError, AttributeError):
        bound_llm = llm
    graph = build_graph(bound_llm, pm, tool_registry=registry).compile()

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

    pred = _extract_pred(tool_results, final_reply)
    pred["routed_skill"] = routed_skill
    pred["routing_failure_mode"] = None

    if program is not None:
        # POST-harness composition: the harness gives us the trace + routing
        # signal; the program gives us the structured pred that MIPROv2
        # optimizes. Run sync — dspy.Module.__call__ is sync; harness was the
        # async piece.
        prog_pred = program(user_query=user_query, merchant_state=merchant_state)
        pred["queried_skus"] = list(getattr(prog_pred, "queried_skus", []) or [])
        pred["queried_inventory"] = dict(getattr(prog_pred, "queried_inventory", {}) or {})
        pred["alerts"] = list(getattr(prog_pred, "alerts", []) or [])

    pred["wall_ms"] = int((time.perf_counter() - t0) * 1000)
    return pred


# Helper kept module-private; exposed via tests for assertion convenience.
__all__ = ["run_case"]
