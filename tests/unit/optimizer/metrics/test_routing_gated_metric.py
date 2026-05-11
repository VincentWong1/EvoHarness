"""Tests for `make_routing_gated_metric` (Phase E3).

Hard-constraint pattern: if `routing_recall < gate_threshold` the candidate
gets 0.0; otherwise the wrapped base_metric value passes through. The
purpose is to keep routing-correctness OUTSIDE the optimization signal
(per `test_routing_recall_not_in_training_metric` and the project memory)
while still letting MIPROv2 reject candidates whose description rewrite
breaks routing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import dspy
import pytest

from self_deep_agents.optimizer.metrics import inventory_patrol as M
from self_deep_agents.optimizer.metrics.inventory_patrol import (
    _pred_to_dict,
    make_routing_gated_metric,
)


_GOLD_BASE = {
    "expected_must_have_skus": ["a", "b"],
    "expected_inventory": {"a": 10, "b": 20},
}


def _example(**extra: Any) -> dspy.Example:
    return dspy.Example(**{**_GOLD_BASE, **extra})


# ---------- gate behavior ----------


def test_routing_correct_passes_through_base_metric() -> None:
    M.set_latency_half_ms(8000)
    metric = make_routing_gated_metric(expected_skill="inventory_patrol")
    pred = {
        "queried_skus": ["a", "b"],
        "queried_inventory": {"a": 10, "b": 20},
        "tool_call_count": 2,
        "wall_ms": 8000,  # at half → latency_score = 0.5
        "routed_skill": "inventory_patrol",
        "routing_failure_mode": None,
    }
    score = metric(_example(), pred)
    # base = training_metric → r=1, a=1,
    # efficiency = 0.7·steps_score(2)=0.75 + 0.3·latency_score(8000)=0.5 = 0.675
    # → 0.6 + 0.3 + 0.0675 = 0.9675
    assert score == pytest.approx(0.9675, abs=1e-6)


def test_routing_wrong_returns_zero_regardless_of_base() -> None:
    """Even a perfect SKU pred must score 0 if routing missed."""
    metric = make_routing_gated_metric(expected_skill="inventory_patrol")
    pred = {
        "queried_skus": ["a", "b"],
        "queried_inventory": {"a": 10, "b": 20},
        "tool_call_count": 0,
        "routed_skill": "merchant_negative_review_handle",
        "routing_failure_mode": "wrong_skill_selected",
    }
    assert metric(_example(), pred) == 0.0


def test_routing_no_match_returns_zero() -> None:
    metric = make_routing_gated_metric(expected_skill="inventory_patrol")
    pred = {
        "queried_skus": ["a", "b"],
        "queried_inventory": {"a": 10, "b": 20},
        "tool_call_count": 0,
        "routed_skill": None,
        "routing_failure_mode": "no_skill_matched",
    }
    assert metric(_example(), pred) == 0.0


def test_router_disabled_treated_as_pass() -> None:
    """Pred with no router signals at all (both fields None) → vacuous pass.
    Exists so `tests/unit/scripts/...` can compose with non-router runs."""
    M.set_latency_half_ms(8000)
    metric = make_routing_gated_metric(expected_skill="inventory_patrol")
    pred = {
        "queried_skus": ["a", "b"],
        "queried_inventory": {"a": 10, "b": 20},
        "tool_call_count": 2,
        "wall_ms": 8000,  # latency_score(8000) = 0.5
        "routed_skill": None,
        "routing_failure_mode": None,
    }
    # efficiency = 0.7·0.75 + 0.3·0.5 = 0.675; training = 0.9 + 0.0675 = 0.9675
    assert metric(_example(), pred) == pytest.approx(0.9675, abs=1e-6)


# ---------- threshold + invariants ----------


def test_gate_threshold_invalid_rejected() -> None:
    with pytest.raises(ValueError):
        make_routing_gated_metric(expected_skill="x", gate_threshold=1.5)
    with pytest.raises(ValueError):
        make_routing_gated_metric(expected_skill="x", gate_threshold=-0.1)


def test_gate_threshold_zero_lets_routing_failures_through() -> None:
    """Sanity: at threshold=0, the routing condition `rr < 0` is unsatisfiable
    so the gate becomes a no-op."""
    metric = make_routing_gated_metric(expected_skill="inventory_patrol", gate_threshold=0.0)
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 0,
        "routed_skill": "wrong",
        "routing_failure_mode": "wrong_skill_selected",
    }
    # base score is non-zero (recall=0.5, accuracy=1.0, steps_score=1.0)
    assert metric(_example(), pred) > 0.0


def test_does_not_modify_training_metric_definition() -> None:
    """Guard the architectural invariant: training_metric must STILL exclude
    routing_recall in the wrapped metric; the gate is external composition,
    not formula change."""
    pred_correct = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 2,
        "routed_skill": "inventory_patrol",
        "routing_failure_mode": None,
    }
    pred_wrong = {**pred_correct, "routed_skill": "other", "routing_failure_mode": "wrong_skill_selected"}
    gold = {
        "expected_must_have_skus": ["a"],
        "expected_inventory": {"a": 10},
    }
    # Direct call to base training_metric is invariant under routing changes.
    assert M.training_metric(pred_correct, gold) == M.training_metric(pred_wrong, gold)


# ---------- pred coercion ----------


def test_pred_to_dict_dict_passes_through() -> None:
    d = {"queried_skus": ["a"], "alerts": []}
    assert _pred_to_dict(d) is d


def test_pred_to_dict_dspy_prediction_object() -> None:
    pred = dspy.Prediction(
        queried_skus=["a", "b"],
        queried_inventory={"a": 1},
        alerts=[],
    )
    out = _pred_to_dict(pred)
    assert out["queried_skus"] == ["a", "b"]
    assert out["queried_inventory"] == {"a": 1}
    assert out["alerts"] == []


def test_pred_to_dict_simplenamespace_handled() -> None:
    pred = SimpleNamespace(queried_skus=["x"], queried_inventory={}, alerts=[])
    out = _pred_to_dict(pred)
    assert out["queried_skus"] == ["x"]


def test_pred_to_dict_unknown_object_returns_empty() -> None:
    class Foo:
        pass

    assert _pred_to_dict(Foo()) == {}


# ---------- gold extraction ----------


def test_gold_pulled_from_example_labels() -> None:
    """Routing gate must respect example.labels() not example top-level dict —
    DSPy splits inputs vs outputs and metrics traditionally read labels()."""
    metric = make_routing_gated_metric(expected_skill="inventory_patrol")
    ex = dspy.Example(
        user_query="x",
        merchant_state={},
        expected_must_have_skus=["a"],
        expected_inventory={"a": 10},
    ).with_inputs("user_query", "merchant_state")
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 0,
        "routed_skill": "inventory_patrol",
        "routing_failure_mode": None,
    }
    score = metric(ex, pred)
    # r=1, a=1, s=1 → 1.0
    assert score == pytest.approx(1.0, abs=1e-6)


def test_expected_skill_from_constructor_overrides_missing_gold_field() -> None:
    """Even if example doesn't carry expected_skill, the constructor's value
    is used for the routing check."""
    metric = make_routing_gated_metric(expected_skill="inventory_patrol")
    ex = dspy.Example(
        expected_must_have_skus=["a"],
        expected_inventory={"a": 10},
    )
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "routed_skill": "wrong",  # must trip the gate
        "routing_failure_mode": "wrong_skill_selected",
    }
    assert metric(ex, pred) == 0.0


def test_example_carrying_expected_skill_takes_precedence_over_default() -> None:
    """If the example already has expected_skill, the metric uses THAT (not
    the constructor's default). Guarantees future router-multi-skill datasets
    don't get silently coerced to one target."""
    metric = make_routing_gated_metric(expected_skill="other_default")
    ex = dspy.Example(
        expected_must_have_skus=["a"],
        expected_inventory={"a": 10},
        expected_skill="inventory_patrol",
    )
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 0,
        "routed_skill": "inventory_patrol",
        "routing_failure_mode": None,
    }
    # Routes correctly to inventory_patrol → not 0
    assert metric(ex, pred) > 0.0
