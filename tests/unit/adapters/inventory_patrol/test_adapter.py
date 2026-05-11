"""Smoke tests for InventoryPatrolAdapter (Stage B5).

Verifies:
1. Adapter resolves via the registry + conforms to SkillAdapter Protocol.
2. extract_inputs / extract_gold read the inventory_patrol case shape
   (`case["context"]...`, `case["expected_*"]`) correctly.
3. extract_pred walks HarnessOutput.tool_call_trace, picks only successful
   `shop-commodity group list` calls, parses skuName/stock.
4. archetype regex matches `syn_<name>_<n>`; stratum_key prefers failure mode.
5. harness_tools builds a fresh OpenClawCliMock per case (tools list has 1
   BaseTool).
6. Framework-level metrics dispatch correctly via the adapter's
   recall_fields / accuracy_fields (locks the "no hard-coded field
   names in framework" invariant against regression).
"""

from __future__ import annotations

import json

import pytest
from langchain_core.tools import BaseTool

from self_deep_agents.adapters import get_adapter
from self_deep_agents.adapters.inventory_patrol import InventoryPatrolAdapter
from self_deep_agents.optimizer.adapter import HarnessOutput, SkillAdapter
from self_deep_agents.optimizer.metrics import framework as F


def test_registry_resolves_inventory_patrol():
    adapter = get_adapter("inventory_patrol")
    assert isinstance(adapter, InventoryPatrolAdapter)
    assert isinstance(adapter, SkillAdapter)
    assert adapter.name == "inventory_patrol"


def test_registry_raises_on_unknown_skill():
    with pytest.raises(KeyError, match="unknown skill_name"):
        get_adapter("nonexistent_skill")


def test_extract_inputs_pulls_from_context():
    adapter = InventoryPatrolAdapter()
    case = {
        "context": {
            "user_query": "巡检必选品库存",
            "merchant_state": {"shop_id": 42, "groups": []},
        }
    }
    inputs = adapter.extract_inputs(case)
    assert inputs == {
        "user_query": "巡检必选品库存",
        "merchant_state": {"shop_id": 42, "groups": []},
    }


def test_extract_gold_includes_metrics_and_routing_fields():
    adapter = InventoryPatrolAdapter()
    case = {
        "case_id": "syn_single_req_threshold_01",
        "context": {},
        "expected_must_have_skus": ["酱料包"],
        "expected_inventory": {"酱料包": 99},
        "expected_alerts": [{"skuName": "酱料包", "stock": 99, "maxStock": 1000}],
        "failure_modes_observed": ["F1_skipped_group"],
        "expected_skill": "inventory_patrol",
    }
    gold = adapter.extract_gold(case)
    assert gold["expected_must_have_skus"] == ["酱料包"]
    assert gold["expected_inventory"] == {"酱料包": 99}
    assert gold["expected_skill"] == "inventory_patrol"
    assert gold["case_id"] == "syn_single_req_threshold_01"


def test_extract_gold_defaults_expected_skill_for_legacy_cases():
    """Legacy eval_sets pre-routing don't carry expected_skill; adapter
    defaults to 'inventory_patrol' so routing_recall has a target."""
    adapter = InventoryPatrolAdapter()
    gold = adapter.extract_gold({"case_id": "x", "context": {}})
    assert gold["expected_skill"] == "inventory_patrol"


def test_extract_pred_parses_group_list_output():
    adapter = InventoryPatrolAdapter()
    payload = json.dumps([
        {"skuName": "酱料包", "stock": 99, "maxStock": 1000},
        {"skuName": "筷子", "stock": 500, "maxStock": 500},
    ])
    harness = HarnessOutput(
        tool_call_trace=[
            {
                "arguments": {"command": "napos-cli shop-commodity group list --group-id R"},
                "output": payload,
                "error": None,
            }
        ]
    )
    pred = adapter.extract_pred(harness)
    assert pred["queried_skus"] == ["酱料包", "筷子"]
    assert pred["queried_inventory"] == {"酱料包": 99, "筷子": 500}


def test_extract_pred_skips_errored_calls():
    adapter = InventoryPatrolAdapter()
    harness = HarnessOutput(
        tool_call_trace=[
            {
                "arguments": {"command": "napos-cli shop-commodity group list"},
                "output": None,
                "error": "timeout",
            }
        ]
    )
    pred = adapter.extract_pred(harness)
    assert pred["queried_skus"] == []
    assert pred["queried_inventory"] == {}


def test_extract_pred_ignores_non_group_list_commands():
    adapter = InventoryPatrolAdapter()
    harness = HarnessOutput(
        tool_call_trace=[
            {
                "arguments": {"command": "napos-cli shop-commodity stock-adjust"},
                "output": json.dumps([{"skuName": "x", "stock": 1}]),
                "error": None,
            }
        ]
    )
    pred = adapter.extract_pred(harness)
    assert pred["queried_skus"] == []


def test_archetype_regex_matches_synthetic_ids():
    adapter = InventoryPatrolAdapter()
    assert adapter.archetype("syn_no_required_03") == "no_required"
    assert adapter.archetype("syn_single_req_threshold_11") == "single_req_threshold"
    assert adapter.archetype("nonmatching") == "unknown"


def test_stratum_key_prefers_failure_mode():
    adapter = InventoryPatrolAdapter()
    with_failure = {
        "case_id": "syn_foo_01",
        "failure_modes_observed": ["F2_wrong_alert_threshold"],
    }
    assert adapter.stratum_key(with_failure) == "failure:F2_wrong_alert_threshold"

    no_failure = {"case_id": "syn_foo_01", "failure_modes_observed": []}
    assert adapter.stratum_key(no_failure) == "archetype:foo"


def test_harness_tools_builds_fresh_mock_per_case():
    adapter = InventoryPatrolAdapter()
    case_a = {"context": {"merchant_state": {"shop_id": 1}, "injected_cli_failure": None}}
    tools_a = adapter.harness_tools(case_a)
    assert len(tools_a) == 1
    assert isinstance(tools_a[0], BaseTool)

    case_b = {
        "context": {"merchant_state": {"shop_id": 2}, "injected_cli_failure": "timeout"}
    }
    tools_b = adapter.harness_tools(case_b)
    assert tools_b[0] is not tools_a[0]  # fresh instances, no cross-case leak


def test_framework_metrics_dispatch_through_adapter():
    """Locks the invariant that framework metrics read field names from the
    adapter — no inventory_patrol field names hard-coded in framework code."""
    adapter = InventoryPatrolAdapter()
    pred = {"queried_skus": ["酱料包"], "queried_inventory": {"酱料包": 99}}
    gold = {"expected_must_have_skus": ["酱料包"], "expected_inventory": {"酱料包": 99}}
    assert F.recall_metric(pred, gold, adapter) == 1.0
    assert F.accuracy_metric(pred, gold, adapter) == 1.0


def test_expansion_dimensions_cover_core_payload_axes():
    adapter = InventoryPatrolAdapter()
    dims = adapter.expansion_dimensions()
    field_paths = {d.field_path for d in dims}
    # Spot-check the headline axes are declared (exact list is adapter-owned;
    # this is a non-empty sanity check, not a schema lock).
    assert any("stock" in p for p in field_paths)
    assert any("injected_cli_failure" in p for p in field_paths)
    assert len(dims) >= 3
