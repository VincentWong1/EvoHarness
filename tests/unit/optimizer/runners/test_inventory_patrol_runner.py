"""End-to-end runner tests using FakeChatModel — no LLM API calls.

Verifies the runner wires SKILL.md → graph → mock → pred correctly across:
- success path (alert case mirroring traj_003)
- failure path (timeout injection mirroring traj_001/002)
- multi-call path (groups → group list → final reply)
- vacuous case (no_required: agent should not query anything)

We script the FakeChatModel's tool_calls explicitly so the test asserts the
runner's plumbing, not the LLM's planning quality.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from self_deep_agents.contracts.failure_taxonomy import FailureMode
from self_deep_agents.optimizer.runners.inventory_patrol_runner import run_case

_SKILL_MD_FAKE = "You are inventory_patrol. Use bash to call napos-cli."

_SUCCESS_CASE = {
    "case_id": "syn_single_req_threshold_01",
    "context": {
        "user_query": "巡检",
        "merchant_state": {
            "groups": [
                {
                    "groupGlobalId": "gr1",
                    "categoryName": "必选品",
                    "categoryMode": "REQUIRED",
                    "skus": [
                        {"skuName": "餐具包", "stock": 23, "maxStock": 1000},
                        {"skuName": "辣度", "stock": 10000, "maxStock": 10000},
                    ],
                }
            ]
        },
    },
}

_NO_REQUIRED_CASE = {
    "case_id": "syn_no_required_01",
    "context": {
        "user_query": "巡检",
        "merchant_state": {
            "groups": [{"groupGlobalId": "g0", "categoryName": "饮品", "categoryMode": "NORMAL"}]
        },
    },
}

_TIMEOUT_CASE = {
    "case_id": "syn_cli_failure_timeout",
    "context": {
        "user_query": "巡检",
        "merchant_state": {
            "groups": [
                {
                    "groupGlobalId": "gr1",
                    "categoryName": "必选品",
                    "categoryMode": "REQUIRED",
                    "skus": [{"skuName": "餐具包", "stock": 23, "maxStock": 1000}],
                }
            ]
        },
        "injected_cli_failure": FailureMode.TIMEOUT.value,
    },
}


def _llm_with_messages(messages: list[AIMessage]) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter(messages))


@pytest.mark.asyncio
async def test_success_path_extracts_skus_and_inventory() -> None:
    llm = _llm_with_messages(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {"command": "napos-cli shop-commodity groups --json"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {
                            "command": "napos-cli shop-commodity group list --group-id gr1 --json"
                        },
                        "id": "c2",
                    }
                ],
            ),
            AIMessage(content="**库存告警** 餐具包 23/1000；辣度 10000/10000 充足。"),
        ]
    )
    pred = await run_case(skill_md_text=_SKILL_MD_FAKE, case=_SUCCESS_CASE, llm=llm)

    assert pred["queried_skus"] == ["餐具包", "辣度"]
    assert pred["queried_inventory"] == {"餐具包": 23, "辣度": 10000}
    assert pred["tool_call_count"] == 2
    assert "库存告警" in pred["final_reply"]


@pytest.mark.asyncio
async def test_no_required_case_agent_only_lists_groups() -> None:
    """When no REQUIRED group exists, agent should NOT call group list — pred reflects that."""
    llm = _llm_with_messages(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {"command": "napos-cli shop-commodity groups --json"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(content="当前未设置必选品分组，无法巡检。"),
        ]
    )
    pred = await run_case(skill_md_text=_SKILL_MD_FAKE, case=_NO_REQUIRED_CASE, llm=llm)

    assert pred["queried_skus"] == []
    assert pred["queried_inventory"] == {}
    assert pred["tool_call_count"] == 1


@pytest.mark.asyncio
async def test_timeout_failure_yields_no_skus_but_records_call() -> None:
    """Mirrors traj_001/002: agent dispatched but the CLI errored → empty extraction.

    The tool_call_count must still reflect the attempted call (steps_score
    needs to penalize wasted attempts, not pretend they didn't happen).
    """
    llm = _llm_with_messages(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {"command": "napos-cli shop-commodity groups --json"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(content=""),  # empty reply, mirroring real prod silent fail
        ]
    )
    pred = await run_case(skill_md_text=_SKILL_MD_FAKE, case=_TIMEOUT_CASE, llm=llm)

    assert pred["queried_skus"] == []
    assert pred["queried_inventory"] == {}
    assert pred["tool_call_count"] == 1
    # The single failed call should be recorded with error info
    assert pred["tool_call_trace"][0]["error"] is not None
    assert "124" in pred["tool_call_trace"][0]["error"] or "timeout" in pred["tool_call_trace"][0]["error"]


@pytest.mark.asyncio
async def test_pred_shape_matches_metric_contract() -> None:
    """Hard contract with optimizer/metrics/inventory_patrol.py — keys must match."""
    llm = _llm_with_messages([AIMessage(content="ok")])
    minimal_case = {
        "case_id": "shape_test",
        "context": {"user_query": "noop", "merchant_state": {"groups": []}},
    }
    pred = await run_case(skill_md_text=_SKILL_MD_FAKE, case=minimal_case, llm=llm)
    assert set(pred) == {
        "queried_skus",
        "queried_inventory",
        "tool_call_count",
        "tool_call_trace",
        "final_reply",
    }


@pytest.mark.asyncio
async def test_pred_feeds_metrics_without_keyerror() -> None:
    """Smoke: pred → metric round-trip on a minimal case."""
    from self_deep_agents.optimizer.metrics import inventory_patrol as M

    llm = _llm_with_messages(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {
                            "command": "napos-cli shop-commodity group list --group-id gr1 --json"
                        },
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    pred = await run_case(skill_md_text=_SKILL_MD_FAKE, case=_SUCCESS_CASE, llm=llm)
    gold = {
        "expected_must_have_skus": ["餐具包", "辣度"],
        "expected_inventory": {"餐具包": 23, "辣度": 10000},
    }
    rep = M.reporting_metric(pred, gold)
    # Single group-list call against gr1 returns both SKUs → recall=1, accuracy=1
    assert rep["recall"] == 1.0
    assert rep["accuracy"] == 1.0
    assert rep["steps"] == 1
