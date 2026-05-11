"""Smoke tests for optimizer/metrics/framework.py.

Asserts framework metrics dispatch on adapter.recall_fields/accuracy_fields
correctly — i.e. the framework code does NOT hard-code any inventory_patrol
field names.
"""

from __future__ import annotations

import pytest

from self_deep_agents.optimizer.metrics import framework as F


def test_recall_metric_uses_adapter_fields(fake_adapter):
    pred = {"got_items": ["a", "b"]}
    gold = {"expected_items": ["a", "b", "c"]}
    assert F.recall_metric(pred, gold, fake_adapter) == pytest.approx(2 / 3)


def test_recall_metric_vacuous_gold(fake_adapter):
    assert F.recall_metric({}, {"expected_items": []}, fake_adapter) == 1.0
    assert F.recall_metric({}, {}, fake_adapter) == 1.0


def test_accuracy_metric_uses_adapter_fields(fake_adapter):
    pred = {"got_map": {"a": 10, "b": 20}}
    gold = {"expected_map": {"a": 10, "b": 99}}
    # overlap = {a, b}; correct = a only → 0.5
    assert F.accuracy_metric(pred, gold, fake_adapter) == 0.5


def test_accuracy_metric_no_overlap_returns_zero(fake_adapter):
    assert (
        F.accuracy_metric({"got_map": {}}, {"expected_map": {"a": 1}}, fake_adapter)
        == 0.0
    )


def test_accuracy_metric_vacuous_gold(fake_adapter):
    assert F.accuracy_metric({}, {"expected_map": {}}, fake_adapter) == 1.0


def test_steps_score_decay():
    F.set_step_cap(8)
    assert F.steps_score(0) == 1.0
    assert F.steps_score(4) == 0.5
    assert F.steps_score(8) == 0.0
    assert F.steps_score(20) == 0.0  # clamped


def test_latency_score_vacuous_and_half():
    F.set_latency_half_ms(8000)
    assert F.latency_score(None) == 1.0
    assert F.latency_score(0) == 1.0
    assert F.latency_score(8000) == pytest.approx(0.5)


def test_efficiency_score_weighted_sum():
    F.set_step_cap(8)
    F.set_latency_half_ms(8000)
    F.set_efficiency_weights(0.7, 0.3)
    pred = {"tool_call_count": 4, "wall_ms": 8000}  # steps_score=0.5, latency_score=0.5
    assert F.efficiency_score(pred) == pytest.approx(0.5)


def test_training_metric_composes_recall_accuracy_efficiency(fake_adapter):
    F.set_step_cap(8)
    F.set_latency_half_ms(8000)
    F.set_efficiency_weights(0.7, 0.3)
    pred = {"got_items": ["a"], "got_map": {"a": 1}, "tool_call_count": 0, "wall_ms": 0}
    gold = {"expected_items": ["a"], "expected_map": {"a": 1}}
    # r=1.0, a=1.0, e=1.0 → 0.6+0.3+0.1 = 1.0
    assert F.training_metric(pred, gold, fake_adapter) == pytest.approx(1.0)


def test_routing_recall_router_disabled_is_vacuous():
    """Pred without routed_skill AND without routing_failure_mode → 1.0."""
    assert F.routing_recall({}, {"expected_skill": "fake_skill"}) == 1.0


def test_routing_recall_correct_route():
    pred = {"routed_skill": "fake_skill", "routing_failure_mode": None}
    assert F.routing_recall(pred, {"expected_skill": "fake_skill"}) == 1.0


def test_routing_recall_wrong_route():
    pred = {"routed_skill": "other", "routing_failure_mode": "wrong_skill_selected"}
    assert F.routing_recall(pred, {"expected_skill": "fake_skill"}) == 0.0


def test_routing_gated_metric_blocks_wrong_route(fake_adapter):
    """make_routing_gated_metric must return 0.0 when routing is wrong, even
    if the underlying training_metric would score high."""
    import dspy

    metric = F.make_routing_gated_metric(adapter=fake_adapter)

    # Mock dspy.Example
    ex = dspy.Example(
        user_query="q",
        expected_items=["a"],
        expected_map={"a": 1},
        expected_skill="fake_skill",
    ).with_inputs("user_query")

    # Wrong-route pred: would score 1.0 on body, but routing failed
    bad_pred = {
        "got_items": ["a"],
        "got_map": {"a": 1},
        "routed_skill": "other",
        "routing_failure_mode": "wrong_skill_selected",
        "tool_call_count": 0,
        "wall_ms": 0,
    }
    assert metric(ex, bad_pred) == 0.0

    # Correct-route, same body: should pass through to base_metric
    good_pred = {
        **bad_pred,
        "routed_skill": "fake_skill",
        "routing_failure_mode": None,
    }
    assert metric(ex, good_pred) == pytest.approx(1.0)


def test_reporting_metric_includes_all_subscores(fake_adapter):
    pred = {
        "got_items": ["a"],
        "got_map": {"a": 1},
        "tool_call_count": 2,
        "wall_ms": 1000,
    }
    gold = {"expected_items": ["a"], "expected_map": {"a": 1}}
    rep = F.reporting_metric(pred, gold, fake_adapter)
    assert set(rep) >= {
        "recall",
        "accuracy",
        "steps",
        "steps_score",
        "wall_ms",
        "latency_score",
        "efficiency_score",
        "training_score",
        "routing_recall",
    }
    assert rep["recall"] == 1.0
    assert rep["accuracy"] == 1.0
    assert rep["steps"] == 2
