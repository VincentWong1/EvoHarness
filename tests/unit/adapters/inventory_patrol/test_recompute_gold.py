"""Tests for inventory_patrol's recompute_gold() — used by expand_samples.py.

Locks in the rule set:
- expected_must_have_skus: names from REQUIRED groups only
- expected_inventory: {skuName: stock} from REQUIRED groups
- expected_alerts: stock < maxStock * 0.10 AND both numeric AND maxStock > 0
"""

from __future__ import annotations

from self_deep_agents.adapters.inventory_patrol.recompute_gold import recompute_gold


def test_recompute_gold_required_only_no_alert() -> None:
    case = {
        "case_id": "syn_t_01",
        "context": {
            "merchant_state": {
                "groups": [
                    {
                        "groupGlobalId": "g1",
                        "categoryMode": "REQUIRED",
                        "skus": [
                            {"skuName": "酱料包", "stock": 500, "maxStock": 1000},
                        ],
                    }
                ]
            }
        },
    }
    out = recompute_gold(case)
    assert out["expected_must_have_skus"] == ["酱料包"]
    assert out["expected_inventory"] == {"酱料包": 500}
    assert out["expected_alerts"] == []


def test_recompute_gold_alert_below_threshold() -> None:
    case = {
        "case_id": "syn_t_02",
        "context": {
            "merchant_state": {
                "groups": [
                    {
                        "categoryMode": "REQUIRED",
                        "skus": [
                            {"skuName": "筷子", "stock": 50, "maxStock": 1000},  # 5% < 10%
                        ],
                    }
                ]
            }
        },
    }
    out = recompute_gold(case)
    assert out["expected_alerts"] == [
        {"skuName": "筷子", "stock": 50, "maxStock": 1000}
    ]


def test_recompute_gold_on_threshold_strict_less() -> None:
    """stock == 10% * maxStock should NOT alert (< strict inequality)."""
    case = {
        "case_id": "x",
        "context": {
            "merchant_state": {
                "groups": [
                    {
                        "categoryMode": "REQUIRED",
                        "skus": [{"skuName": "a", "stock": 100, "maxStock": 1000}],
                    }
                ]
            }
        },
    }
    out = recompute_gold(case)
    assert out["expected_alerts"] == []


def test_recompute_gold_skips_non_required_groups() -> None:
    case = {
        "case_id": "x",
        "context": {
            "merchant_state": {
                "groups": [
                    {
                        "categoryMode": "NORMAL",
                        "skus": [{"skuName": "不相关", "stock": 0, "maxStock": 100}],
                    },
                    {
                        "categoryMode": "REQUIRED",
                        "skus": [{"skuName": "要的", "stock": 5, "maxStock": 100}],
                    },
                ]
            }
        },
    }
    out = recompute_gold(case)
    assert out["expected_must_have_skus"] == ["要的"]
    assert "不相关" not in out["expected_inventory"]
    # 不相关 stock=0 would alert IF it were REQUIRED, but it's NORMAL → skipped.
    assert out["expected_alerts"] == [
        {"skuName": "要的", "stock": 5, "maxStock": 100}
    ]


def test_recompute_gold_handles_null_or_invalid_fields() -> None:
    """Non-numeric stock / maxStock <= 0 / None → no alert, no crash."""
    case = {
        "case_id": "x",
        "context": {
            "merchant_state": {
                "groups": [
                    {
                        "categoryMode": "REQUIRED",
                        "skus": [
                            {"skuName": "null_stock", "stock": None, "maxStock": 100},
                            {"skuName": "zero_max", "stock": 5, "maxStock": 0},
                            {"skuName": "neg_max", "stock": 1, "maxStock": -10},
                            {"skuName": "no_max", "stock": 1},
                        ],
                    }
                ]
            }
        },
    }
    out = recompute_gold(case)
    # All four SKUs appear in must_have / inventory (those are just mirrors).
    assert set(out["expected_must_have_skus"]) == {
        "null_stock",
        "zero_max",
        "neg_max",
        "no_max",
    }
    # None of them alert — each fails the numeric-and-positive check.
    assert out["expected_alerts"] == []


def test_recompute_gold_empty_merchant_state_noop() -> None:
    case = {"case_id": "x", "context": {"merchant_state": {}}}
    out = recompute_gold(case)
    assert out["expected_must_have_skus"] == []
    assert out["expected_inventory"] == {}
    assert out["expected_alerts"] == []


def test_recompute_gold_preserves_non_gold_fields() -> None:
    case = {
        "case_id": "syn_keep_01",
        "notes": "original note",
        "source": "synthetic_v0",
        "failure_modes_observed": ["F1"],
        "context": {
            "user_query": "查一下",
            "merchant_state": {
                "groups": [
                    {
                        "categoryMode": "REQUIRED",
                        "skus": [{"skuName": "s", "stock": 50, "maxStock": 100}],
                    }
                ]
            },
        },
    }
    out = recompute_gold(case)
    assert out["case_id"] == "syn_keep_01"
    assert out["notes"] == "original note"
    assert out["source"] == "synthetic_v0"
    assert out["failure_modes_observed"] == ["F1"]
    assert out["context"]["user_query"] == "查一下"


def test_recompute_gold_does_not_mutate_input() -> None:
    case = {
        "case_id": "x",
        "expected_must_have_skus": ["STALE"],  # should be overwritten in output
        "context": {
            "merchant_state": {
                "groups": [
                    {
                        "categoryMode": "REQUIRED",
                        "skus": [{"skuName": "real", "stock": 1, "maxStock": 100}],
                    }
                ]
            }
        },
    }
    out = recompute_gold(case)
    assert out["expected_must_have_skus"] == ["real"]
    # Input left intact.
    assert case["expected_must_have_skus"] == ["STALE"]
