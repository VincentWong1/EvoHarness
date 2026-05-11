"""End-to-end runner tests using FakeChatModel — no LLM API calls.

Verifies the runner wires SKILL.md → graph → mock → pred correctly across:
- success path (alert case mirroring traj_003)
- failure path (timeout injection mirroring traj_001/002)
- multi-call path (groups → group list → final reply)
- vacuous case (no_required: agent should not query anything)
- router integration (correct route → graph runs; wrong/none route → short-circuit)
- program mode (POST-harness composition: program overrides pred fields,
  program_description rewrites router input, dspy.configure required)

We script the FakeChatModel's tool_calls explicitly so the test asserts the
runner's plumbing, not the LLM's planning quality.
"""

from __future__ import annotations

import json
from pathlib import Path

import dspy
import pytest
from dspy.utils.dummies import DummyLM
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from self_deep_agents.contracts.failure_taxonomy import FailureMode
from self_deep_agents.contracts.routing_taxonomy import RoutingFailureMode
from self_deep_agents.harness.router.skill_router import (
    NO_MATCH_TOKEN,
    SkillCandidate,
    SkillRouter,
)
from self_deep_agents.optimizer.programs.inventory_patrol_skill_program import (
    InventoryPatrolSkillProgram,
)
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
        "routed_skill",
        "routing_failure_mode",
        "wall_ms",
    }
    # No router → routing fields are None (not the empty string / not absent).
    assert pred["routed_skill"] is None
    assert pred["routing_failure_mode"] is None
    # wall_ms must be a non-negative int (FakeChatModel runs near-instantly,
    # but `time.perf_counter` ticks at sub-ms — never negative).
    assert isinstance(pred["wall_ms"], int) and pred["wall_ms"] >= 0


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


# ---------------------------------------------------------------------------
# Router integration — runner short-circuits on routing failure
# ---------------------------------------------------------------------------


def _make_router_with_skill(tmp_path: Path, name: str, body: str) -> SkillRouter:
    """Build a SkillRouter with a single on-disk skill so get_skill_text works."""
    skill_md = tmp_path / f"{name}.md"
    skill_md.write_text(body, encoding="utf-8")
    cand = SkillCandidate(name=name, description=f"desc {name}", skill_path=skill_md)
    other = SkillCandidate(
        name="merchant_negative_review_handle",
        description="处理当前商家未回复差评",
        skill_path=tmp_path / "neg.md",  # body never read in wrong-route path
    )
    return SkillRouter([cand, other])


@pytest.mark.asyncio
async def test_router_correct_pick_runs_graph(tmp_path) -> None:
    """Router picks the expected skill → graph executes, pred has no failure mode."""
    router = _make_router_with_skill(tmp_path, "inventory_patrol", _SKILL_MD_FAKE)
    # First message is the router pick, then the planner / tool / final-reply chain.
    llm = _llm_with_messages(
        [
            AIMessage(content="inventory_patrol"),  # router pick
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
    pred = await run_case(
        skill_md_text=_SKILL_MD_FAKE,
        case=_SUCCESS_CASE,
        llm=llm,
        router=router,
        expected_skill="inventory_patrol",
    )
    assert pred["routed_skill"] == "inventory_patrol"
    assert pred["routing_failure_mode"] is None
    assert pred["queried_skus"] == ["餐具包", "辣度"]
    # Graph definitely ran — we have tool calls.
    assert pred["tool_call_count"] == 2


@pytest.mark.asyncio
async def test_router_wrong_pick_short_circuits(tmp_path) -> None:
    """Router picks wrong skill → graph does NOT run, pred carries WRONG_SKILL_SELECTED."""
    router = _make_router_with_skill(tmp_path, "inventory_patrol", _SKILL_MD_FAKE)
    # Only the router message is consumed — if the runner tried to run the
    # graph, FakeChatModel's iter would raise StopIteration (which would
    # surface as a test failure rather than silently passing).
    llm = _llm_with_messages([AIMessage(content="merchant_negative_review_handle")])

    pred = await run_case(
        skill_md_text=_SKILL_MD_FAKE,
        case=_SUCCESS_CASE,
        llm=llm,
        router=router,
        expected_skill="inventory_patrol",
    )
    assert pred["routed_skill"] == "merchant_negative_review_handle"
    assert pred["routing_failure_mode"] == RoutingFailureMode.WRONG_SKILL_SELECTED.value
    # Short-circuit invariants: nothing queried, no tool calls.
    assert pred["queried_skus"] == []
    assert pred["queried_inventory"] == {}
    assert pred["tool_call_count"] == 0
    assert pred["tool_call_trace"] == []


@pytest.mark.asyncio
async def test_router_no_match_short_circuits(tmp_path) -> None:
    """Router declines to pick → pred carries NO_SKILL_MATCHED, graph never runs."""
    router = _make_router_with_skill(tmp_path, "inventory_patrol", _SKILL_MD_FAKE)
    llm = _llm_with_messages([AIMessage(content=NO_MATCH_TOKEN)])

    pred = await run_case(
        skill_md_text=_SKILL_MD_FAKE,
        case=_SUCCESS_CASE,
        llm=llm,
        router=router,
        expected_skill="inventory_patrol",
    )
    assert pred["routed_skill"] is None
    assert pred["routing_failure_mode"] == RoutingFailureMode.NO_SKILL_MATCHED.value
    assert pred["tool_call_count"] == 0


@pytest.mark.asyncio
async def test_router_uses_case_expected_skill(tmp_path) -> None:
    """When `expected_skill` arg is None, the runner falls back to case['expected_skill']."""
    router = _make_router_with_skill(tmp_path, "inventory_patrol", _SKILL_MD_FAKE)
    case = {**_SUCCESS_CASE, "expected_skill": "inventory_patrol"}
    llm = _llm_with_messages([AIMessage(content="merchant_negative_review_handle")])

    pred = await run_case(
        skill_md_text=_SKILL_MD_FAKE,
        case=case,
        llm=llm,
        router=router,
        # expected_skill omitted on purpose
    )
    assert pred["routing_failure_mode"] == RoutingFailureMode.WRONG_SKILL_SELECTED.value


# ---------------------------------------------------------------------------
# Program mode (POST-harness composition)
# ---------------------------------------------------------------------------


_PROGRAM_DUMMY_ANSWERS = [
    {
        "queried_skus": '["餐具包", "辣度"]',
        "queried_inventory": '{"餐具包": 23, "辣度": 10000}',
        "alerts": '[{"skuName": "餐具包", "stock": 23, "maxStock": 1000}]',
    }
]


def _harness_llm_for_success_case() -> GenericFakeChatModel:
    """LLM message script that drives _SUCCESS_CASE through the harness."""
    return _llm_with_messages(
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


@pytest.mark.asyncio
async def test_run_case_with_program_overrides_pred_fields() -> None:
    """When program is set, queried_skus/queried_inventory/alerts come from
    the program; harness fields (tool_call_*, final_reply) stay intact."""
    program = InventoryPatrolSkillProgram()
    with dspy.context(lm=DummyLM(answers=_PROGRAM_DUMMY_ANSWERS)):
        pred = await run_case(
            skill_md_text=_SKILL_MD_FAKE,
            case=_SUCCESS_CASE,
            llm=_harness_llm_for_success_case(),
            program=program,
        )
    # Pred fields from program
    assert pred["queried_skus"] == ["餐具包", "辣度"]
    assert pred["queried_inventory"] == {"餐具包": 23, "辣度": 10000}
    assert pred["alerts"] == [{"skuName": "餐具包", "stock": 23, "maxStock": 1000}]
    # Harness fields preserved
    assert pred["tool_call_count"] == 2
    assert "库存告警" in pred["final_reply"]


@pytest.mark.asyncio
async def test_run_case_program_none_matches_legacy_pred_shape() -> None:
    """Regression guard: program=None must produce the same pred shape as
    before (no `alerts` key — that's program-only)."""
    pred = await run_case(
        skill_md_text=_SKILL_MD_FAKE,
        case=_SUCCESS_CASE,
        llm=_harness_llm_for_success_case(),
    )
    assert "alerts" not in pred
    # And the legacy harness extraction still wins
    assert pred["queried_skus"] == ["餐具包", "辣度"]


@pytest.mark.asyncio
async def test_run_case_program_requires_dspy_configure() -> None:
    """Without dspy.configure(lm=...), running with program= must raise —
    otherwise MIPROv2 candidates would silently route through whatever
    happened to be in dspy.settings.lm (potentially a stale/wrong LLM)."""
    program = InventoryPatrolSkillProgram()
    # Force settings.lm to None for this test scope.
    with dspy.context(lm=None):
        with pytest.raises(RuntimeError, match="dspy.configure"):
            await run_case(
                skill_md_text=_SKILL_MD_FAKE,
                case=_SUCCESS_CASE,
                llm=_harness_llm_for_success_case(),
                program=program,
            )


@pytest.mark.asyncio
async def test_run_case_program_description_overrides_router_candidate(tmp_path) -> None:
    """`program_description` should replace `inventory_patrol`'s description
    in a fresh router copy — the caller's router stays untouched."""
    router = _make_router_with_skill(tmp_path, "inventory_patrol", _SKILL_MD_FAKE)
    original_desc = next(c.description for c in router.candidates if c.name == "inventory_patrol")

    program = InventoryPatrolSkillProgram()
    # Same harness script as the router_correct_pick test, prefixed by router pick.
    llm = _llm_with_messages(
        [
            AIMessage(content="inventory_patrol"),  # router pick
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
            AIMessage(content="done"),
        ]
    )
    with dspy.context(lm=DummyLM(answers=_PROGRAM_DUMMY_ANSWERS)):
        pred = await run_case(
            skill_md_text=_SKILL_MD_FAKE,
            case=_SUCCESS_CASE,
            llm=llm,
            router=router,
            expected_skill="inventory_patrol",
            program=program,
            program_description="MIPROv2 候选描述：必选品库存巡检",
        )

    # Router still picked the right skill.
    assert pred["routed_skill"] == "inventory_patrol"
    assert pred["routing_failure_mode"] is None
    # Caller's router was NOT mutated.
    after_desc = next(c.description for c in router.candidates if c.name == "inventory_patrol")
    assert after_desc == original_desc
    # Program pred override flowed through.
    assert pred["queried_skus"] == ["餐具包", "辣度"]
    assert pred["alerts"] == [{"skuName": "餐具包", "stock": 23, "maxStock": 1000}]
