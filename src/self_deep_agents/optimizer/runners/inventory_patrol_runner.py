"""Skill runner for inventory_patrol — feeds a candidate SKILL.md through the
LangGraph harness with the bash-shaped napos-cli mock, then extracts a `pred`
dict for metric scoring.

Output schema (must stay aligned with optimizer/metrics/inventory_patrol.py):
    {
        "queried_skus":      list[str],
        "queried_inventory": dict[str, int | None],
        "tool_call_count":   int,
        "tool_call_trace":   list[dict],
        "final_reply":       str,
    }

Layer-2 fidelity caveat (see data/inventory_patrol/mock_fidelity_report.md):
the mock returns simplified payloads, so `queried_inventory` is parsed from
those simplified shapes — the runner cannot pretend it understands real
napos-cli envelopes. This is intentional: the runner faithfully reflects what
the mock can produce, and the metric absolute values inherit the layer-2 gap.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from self_deep_agents.contracts.failure_taxonomy import FailureMode
from self_deep_agents.harness.graph.builder import build_graph
from self_deep_agents.harness.prompts.manager import PromptManager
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


async def run_case(
    *,
    skill_md_text: str,
    case: dict[str, Any],
    llm: BaseChatModel,
) -> dict[str, Any]:
    """Run a single eval-set case end-to-end through the graph + mock.

    Args:
        skill_md_text: The candidate SKILL.md to evaluate (used as the system
            prompt; PromptManager.set_inline overrides the default template).
        case: One row from eval_set.synthetic.jsonl (or future eval_set.jsonl).
            Must contain `context.user_query` and `context.merchant_state`.
            Optional: `context.injected_cli_failure` (FailureMode value).
        llm: The chat model. For tests, pass a FakeChatModel; for Phase E,
            pass the real LLM bound by `_create_llm`.

    Returns:
        pred dict (see module docstring).
    """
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

    return _extract_pred(tool_results, final_reply)


# Helper kept module-private; exposed via tests for assertion convenience.
__all__ = ["run_case"]
