"""Smoke tests for optimizer/runners/framework.py.

Verifies the framework runner:
1. Dispatches input/tool/pred extraction through the adapter (no hard-coded
   inventory_patrol field names).
2. Short-circuits cleanly on routing failure with framework keys populated.
3. Always attaches framework keys (tool_call_count, tool_call_trace, wall_ms,
   routed_skill, routing_failure_mode) regardless of what adapter.extract_pred
   returns.
"""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from self_deep_agents.contracts.routing_taxonomy import RoutingFailureMode
from self_deep_agents.harness.router.skill_router import (
    NO_MATCH_TOKEN,
    SkillCandidate,
    SkillRouter,
)
from self_deep_agents.optimizer.runners import framework as R


_SKILL_MD = "You are fake_skill. Reply with done."

_CASE = {"case_id": "fake_alpha_01", "q": "do alpha", "want_items": ["a"], "want_map": {"a": 1}}


def _reply_only_llm(reply: str = "done") -> GenericFakeChatModel:
    """LLM that emits one final assistant turn (no tool calls). Lets us test
    the framework runner without the adapter providing any tools."""
    msgs = [AIMessage(content=reply)] * 8  # generous for any test pre-warm
    return GenericFakeChatModel(messages=iter(msgs))


def test_no_router_runs_graph_and_attaches_framework_keys(fake_adapter):
    """Without a router, the graph runs once and pred carries all framework keys."""
    pred = asyncio.run(
        R.run_case(
            adapter=fake_adapter,
            skill_md_text=_SKILL_MD,
            case=_CASE,
            llm=_reply_only_llm(),
            router=None,
        )
    )
    # Adapter contributed empty got_items/got_map (FakeAdapter default)
    assert pred["got_items"] == []
    assert pred["got_map"] == {}
    # Framework attached its own keys
    assert "tool_call_count" in pred
    assert "tool_call_trace" in pred
    assert pred["routed_skill"] is None
    assert pred["routing_failure_mode"] is None
    assert isinstance(pred["wall_ms"], int)
    assert pred["wall_ms"] >= 0


def test_routing_failure_short_circuits_without_running_graph(fake_adapter):
    """If router picks a non-expected skill, graph is NOT run; pred has
    routing_failure_mode set and framework keys are still present."""
    # Router LLM returns NO_MATCH so router records no_skill_matched
    router_llm = GenericFakeChatModel(messages=iter([AIMessage(content=NO_MATCH_TOKEN)]))
    router = SkillRouter(
        [SkillCandidate(name="other_skill", description="x", skill_path=None)]
    )
    pred = asyncio.run(
        R.run_case(
            adapter=fake_adapter,
            skill_md_text=_SKILL_MD,
            case=_CASE,
            llm=router_llm,
            router=router,
            expected_skill="fake_skill",
        )
    )
    assert pred["routing_failure_mode"] == RoutingFailureMode.NO_SKILL_MATCHED.value
    assert pred["tool_call_count"] == 0
    assert pred["tool_call_trace"] == []
    # Adapter still got asked for default-shape pred
    assert pred["got_items"] == []
    assert pred["got_map"] == {}


def test_user_query_pulled_from_adapter_inputs(fake_adapter):
    """The framework runner MUST read user_query from adapter.extract_inputs(case),
    not from a hard-coded case path. FakeAdapter maps case['q'] → user_query."""
    captured = {}

    original_extract_inputs = fake_adapter.extract_inputs

    def spy(case):
        result = original_extract_inputs(case)
        captured["inputs"] = result
        return result

    fake_adapter.extract_inputs = spy  # type: ignore[method-assign]

    asyncio.run(
        R.run_case(
            adapter=fake_adapter,
            skill_md_text=_SKILL_MD,
            case=_CASE,
            llm=_reply_only_llm(),
            router=None,
        )
    )
    assert captured["inputs"] == {"user_query": "do alpha"}


def test_extract_pred_called_with_harness_output(fake_adapter):
    """Verifies the framework hands a HarnessOutput (not a raw dict) to the
    adapter — locks the typed-contract guarantee."""
    from self_deep_agents.optimizer.adapter import HarnessOutput

    captured = {}
    original = fake_adapter.extract_pred

    def spy(harness_output):
        captured["harness_output"] = harness_output
        return original(harness_output)

    fake_adapter.extract_pred = spy  # type: ignore[method-assign]

    asyncio.run(
        R.run_case(
            adapter=fake_adapter,
            skill_md_text=_SKILL_MD,
            case=_CASE,
            llm=_reply_only_llm("done"),
            router=None,
        )
    )
    assert isinstance(captured["harness_output"], HarnessOutput)
    assert captured["harness_output"].case_id == "fake_alpha_01"
    assert captured["harness_output"].final_reply == "done"
    assert captured["harness_output"].routing_failure_mode is None
