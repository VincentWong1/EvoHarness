"""Tests for the inventory_patrol DSPy Signatures + composite program.

No real LLM calls: we use dspy.utils.dummies.DummyLM to script outputs.

Coverage:
- Signature structural contract (input/output fields + types in descriptions).
- known_issue references (#2 multi-group, #3 full enumeration, #4 maxStock).
- Predict + DummyLM round-trip for each Signature.
- InventoryPatrolProgram composes the three correctly end-to-end on a
  small synthetic scenario, including the multi-REQUIRED + maxStock-null
  edge cases.
"""

from __future__ import annotations

import json
from typing import Any

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from self_deep_agents.optimizer.programs.inventory_patrol import (
    EnumerateGroupSkus,
    InventoryPatrolProgram,
    SelectRequiredGroups,
    StockAlertDecision,
)


# ---------- structural contract ----------


def test_select_required_groups_structure() -> None:
    ins = list(SelectRequiredGroups.input_fields.keys())
    outs = list(SelectRequiredGroups.output_fields.keys())
    assert ins == ["groups"]
    assert set(outs) == {"required_group_ids", "reasoning"}


def test_enumerate_group_skus_structure() -> None:
    ins = list(EnumerateGroupSkus.input_fields.keys())
    outs = list(EnumerateGroupSkus.output_fields.keys())
    assert ins == ["group_id", "raw_list_response"]
    assert set(outs) == {"skus", "stock_by_sku", "max_stock_by_sku", "extraction_notes"}


def test_stock_alert_decision_structure() -> None:
    ins = list(StockAlertDecision.input_fields.keys())
    outs = list(StockAlertDecision.output_fields.keys())
    assert ins == ["skus", "stock_by_sku", "max_stock_by_sku"]
    assert set(outs) == {"alerts", "skipped_skus_with_reason"}


def test_signatures_reference_known_issues_in_docstrings() -> None:
    """Docstrings are the only place the DSPy optimizer sees WHY a field matters.
    If someone 'simplifies' these away, optimizer demos lose critical context."""
    assert "issue #2" in SelectRequiredGroups.__doc__
    assert "multi" in SelectRequiredGroups.__doc__.lower()
    assert "issue #3" in EnumerateGroupSkus.__doc__
    assert "issue #4" in StockAlertDecision.__doc__


def test_stock_alert_doc_mentions_maxstock_edges() -> None:
    doc = StockAlertDecision.__doc__
    for edge in ("None", "missing", "0", "negative"):
        assert edge in doc


# ---------- Predict + DummyLM round-trip ----------


def _lm_returning(*responses: dict[str, Any]) -> DummyLM:
    return DummyLM(list(responses))


def test_select_predict_with_dummy_lm_returns_scripted_ids() -> None:
    lm = _lm_returning(
        {"required_group_ids": ["gr1", "gr3"], "reasoning": "categoryMode is REQUIRED on gr1, gr3."}
    )
    dspy.configure(lm=lm)
    predict = dspy.Predict(SelectRequiredGroups)
    groups = [
        {"groupGlobalId": "gr1", "categoryName": "必选品", "categoryMode": "REQUIRED"},
        {"groupGlobalId": "g2", "categoryName": "饮品", "categoryMode": "NORMAL"},
        {"groupGlobalId": "gr3", "categoryName": "小料", "categoryMode": "REQUIRED"},
    ]
    result = predict(groups=groups)
    assert result.required_group_ids == ["gr1", "gr3"]
    assert "REQUIRED" in result.reasoning


def test_enumerate_predict_surfaces_notes_on_malformed_response() -> None:
    lm = _lm_returning(
        {
            "skus": [],
            "stock_by_sku": {},
            "max_stock_by_sku": {},
            "extraction_notes": "truncated JSON at offset 42",
        }
    )
    dspy.configure(lm=lm)
    predict = dspy.Predict(EnumerateGroupSkus)
    result = predict(group_id="gr1", raw_list_response='[{"skuName": "cup", "stoc')
    assert result.skus == []
    assert "truncated" in result.extraction_notes


def test_decide_predict_skips_invalid_maxstock() -> None:
    lm = _lm_returning(
        {
            "alerts": [{"skuName": "低库存品", "stock": 3, "maxStock": 100}],
            "skipped_skus_with_reason": [
                {"skuName": "无效品", "reason": "maxStock=0 (invalid semantics)"}
            ],
        }
    )
    dspy.configure(lm=lm)
    predict = dspy.Predict(StockAlertDecision)
    result = predict(
        skus=["低库存品", "无效品", "充足品"],
        stock_by_sku={"低库存品": 3, "无效品": 50, "充足品": 80},
        max_stock_by_sku={"低库存品": 100, "无效品": 0, "充足品": 100},
    )
    assert result.alerts == [{"skuName": "低库存品", "stock": 3, "maxStock": 100}]
    assert result.skipped_skus_with_reason[0]["reason"].startswith("maxStock=0")


# ---------- Composite program end-to-end ----------


def test_inventory_patrol_program_end_to_end_with_multi_required() -> None:
    """Script the composite: select returns 2 REQUIRED → enumerate called twice
    → decide combines SKUs across groups. Verifies the Module plumbing doesn't
    drop groups or double-count."""
    lm = DummyLM(
        [
            # SelectRequiredGroups
            {"required_group_ids": ["gr1", "gr2"], "reasoning": "两组都是 REQUIRED"},
            # EnumerateGroupSkus for gr1
            {
                "skus": ["A"],
                "stock_by_sku": {"A": 5},
                "max_stock_by_sku": {"A": 100},
                "extraction_notes": "",
            },
            # EnumerateGroupSkus for gr2
            {
                "skus": ["B"],
                "stock_by_sku": {"B": 50},
                "max_stock_by_sku": {"B": 100},
                "extraction_notes": "",
            },
            # StockAlertDecision
            {
                "alerts": [{"skuName": "A", "stock": 5, "maxStock": 100}],
                "skipped_skus_with_reason": [],
            },
        ]
    )
    dspy.configure(lm=lm)
    program = InventoryPatrolProgram()
    out = program.forward(
        groups=[
            {"groupGlobalId": "gr1", "categoryName": "必选1", "categoryMode": "REQUIRED"},
            {"groupGlobalId": "gr2", "categoryName": "必选2", "categoryMode": "REQUIRED"},
            {"groupGlobalId": "g3", "categoryName": "普通", "categoryMode": "NORMAL"},
        ],
        list_responses={
            "gr1": '[{"skuName":"A","stock":5,"maxStock":100}]',
            "gr2": '[{"skuName":"B","stock":50,"maxStock":100}]',
        },
    )
    assert out.required_group_ids == ["gr1", "gr2"]
    assert out.queried_skus == ["A", "B"]
    assert out.stock_by_sku == {"A": 5, "B": 50}
    assert out.alerts == [{"skuName": "A", "stock": 5, "maxStock": 100}]
    assert out.skipped_skus_with_reason == []


def test_inventory_patrol_program_no_required_group_skips_downstream() -> None:
    """When Select returns []: enumerate/decide must NOT be called (DummyLM
    would raise StopIteration), and the output must reflect an empty run."""
    lm = DummyLM(
        [
            # Only the Select call should consume from the LM queue.
            {"required_group_ids": [], "reasoning": "no REQUIRED groups present"}
        ]
    )
    dspy.configure(lm=lm)
    program = InventoryPatrolProgram()
    out = program.forward(
        groups=[{"groupGlobalId": "g0", "categoryName": "普通", "categoryMode": "NORMAL"}],
        list_responses={},
    )
    assert out.required_group_ids == []
    assert out.queried_skus == []
    assert out.alerts == []
    assert out.skipped_skus_with_reason == []


def test_inventory_patrol_program_propagates_extraction_notes() -> None:
    """An enumerate failure on one group should not hide; it lands in
    per_group_notes so metrics/debug can see it."""
    lm = DummyLM(
        [
            {"required_group_ids": ["gr1"], "reasoning": "gr1 is REQUIRED"},
            {
                "skus": [],
                "stock_by_sku": {},
                "max_stock_by_sku": {},
                "extraction_notes": "truncated JSON at offset 12",
            },
            # decide not called because skus is empty, per forward() logic
        ]
    )
    dspy.configure(lm=lm)
    program = InventoryPatrolProgram()
    out = program.forward(
        groups=[{"groupGlobalId": "gr1", "categoryName": "必选", "categoryMode": "REQUIRED"}],
        list_responses={"gr1": '[{"sku'},
    )
    assert out.per_group_notes == {"gr1": "truncated JSON at offset 12"}
    assert out.queried_skus == []
    assert out.alerts == []
