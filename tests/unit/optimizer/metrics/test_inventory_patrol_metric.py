"""Tests for inventory_patrol metrics (Phase C).

Verifies: vacuous gold = 1.0, full mismatch = 0, full match = 1, partial credit
is linear, training_metric stays smooth (no hard 0 cutoffs that would collapse
DSPy demo pools), and STEP_CAP can be repinned.
"""

from __future__ import annotations

import pytest

from self_deep_agents.optimizer.metrics import inventory_patrol as M


@pytest.fixture(autouse=True)
def _reset_step_cap():
    """Each test starts with the default STEP_CAP."""
    original = M.STEP_CAP
    M.STEP_CAP = M.STEP_CAP_DEFAULT
    yield
    M.STEP_CAP = original


# ---------- recall ----------

def test_recall_vacuous_gold_returns_one() -> None:
    assert M.recall_metric({"queried_skus": []}, {"expected_must_have_skus": []}) == 1.0


def test_recall_full_match() -> None:
    pred = {"queried_skus": ["a", "b", "c"]}
    gold = {"expected_must_have_skus": ["a", "b", "c"]}
    assert M.recall_metric(pred, gold) == 1.0


def test_recall_partial() -> None:
    pred = {"queried_skus": ["a"]}
    gold = {"expected_must_have_skus": ["a", "b", "c", "d"]}
    assert M.recall_metric(pred, gold) == 0.25


def test_recall_zero_when_nothing_queried() -> None:
    pred = {"queried_skus": []}
    gold = {"expected_must_have_skus": ["a", "b"]}
    assert M.recall_metric(pred, gold) == 0.0


def test_recall_extra_queried_skus_dont_help_or_hurt() -> None:
    pred = {"queried_skus": ["a", "b", "z"]}
    gold = {"expected_must_have_skus": ["a", "b"]}
    assert M.recall_metric(pred, gold) == 1.0


# ---------- accuracy ----------

def test_accuracy_vacuous_gold_returns_one() -> None:
    assert M.accuracy_metric({"queried_inventory": {}}, {"expected_inventory": {}}) == 1.0


def test_accuracy_full_match() -> None:
    pred = {"queried_inventory": {"a": 10, "b": 20}}
    gold = {"expected_inventory": {"a": 10, "b": 20}}
    assert M.accuracy_metric(pred, gold) == 1.0


def test_accuracy_partial_match_over_overlap() -> None:
    pred = {"queried_inventory": {"a": 10, "b": 99}}  # b wrong
    gold = {"expected_inventory": {"a": 10, "b": 20}}
    assert M.accuracy_metric(pred, gold) == 0.5


def test_accuracy_excludes_unqueried_skus_from_denominator() -> None:
    """If agent didn't query c, that's a recall miss — don't double-penalize accuracy."""
    pred = {"queried_inventory": {"a": 10, "b": 20}}
    gold = {"expected_inventory": {"a": 10, "b": 20, "c": 30}}
    assert M.accuracy_metric(pred, gold) == 1.0


def test_accuracy_zero_when_no_overlap() -> None:
    pred = {"queried_inventory": {"x": 1}}
    gold = {"expected_inventory": {"a": 10}}
    assert M.accuracy_metric(pred, gold) == 0.0


def test_accuracy_handles_null_value_match() -> None:
    """gold may have null for invalid maxStock cases — match must include None==None."""
    pred = {"queried_inventory": {"a": None}}
    gold = {"expected_inventory": {"a": None}}
    assert M.accuracy_metric(pred, gold) == 1.0


# ---------- tool_call_steps + steps_score ----------

def test_tool_call_steps_prefers_count_field() -> None:
    pred = {"tool_call_count": 3, "tool_call_trace": ["a", "b"]}
    assert M.tool_call_steps(pred) == 3


def test_tool_call_steps_falls_back_to_trace_len() -> None:
    pred = {"tool_call_trace": ["a", "b", "c"]}
    assert M.tool_call_steps(pred) == 3


def test_tool_call_steps_zero_when_neither_present() -> None:
    assert M.tool_call_steps({}) == 0


def test_steps_score_zero_steps_full_score() -> None:
    assert M.steps_score(0) == 1.0


def test_steps_score_at_cap_is_zero() -> None:
    M.set_step_cap(8)
    assert M.steps_score(8) == 0.0


def test_steps_score_above_cap_is_clamped_zero() -> None:
    M.set_step_cap(8)
    assert M.steps_score(20) == 0.0


def test_steps_score_is_smooth_between_cap_endpoints() -> None:
    """Smoothness sanity: monotonically decreasing, no plateau in the middle."""
    M.set_step_cap(10)
    scores = [M.steps_score(i) for i in range(11)]
    for a, b in zip(scores, scores[1:]):
        assert a >= b
    assert scores[5] == pytest.approx(0.5)


def test_set_step_cap_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        M.set_step_cap(0)
    with pytest.raises(ValueError):
        M.set_step_cap(-1)


# ---------- training_metric ----------

def test_training_metric_full_match_is_one() -> None:
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 0,
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    assert M.training_metric(pred, gold) == pytest.approx(1.0)


def test_training_metric_zero_recall_zero_accuracy_keeps_steps_floor() -> None:
    """Smoothness check: even fully-wrong predictions get the steps_score floor.

    BootstrapFewShot demo pool would collapse to all 0 if any low-quality
    candidate scored exactly 0. The 0.1 * steps_score keeps a non-zero gradient.
    """
    pred = {"queried_skus": [], "queried_inventory": {}, "tool_call_count": 0}
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    score = M.training_metric(pred, gold)
    assert score == pytest.approx(0.1)
    assert score > 0


def test_training_metric_in_unit_interval() -> None:
    """All inputs must produce score ∈ [0, 1]."""
    M.set_step_cap(5)
    cases = [
        ({"queried_skus": [], "queried_inventory": {}, "tool_call_count": 100},
         {"expected_must_have_skus": ["x"], "expected_inventory": {"x": 1}}),
        ({"queried_skus": ["x"], "queried_inventory": {"x": 1}, "tool_call_count": 0},
         {"expected_must_have_skus": ["x"], "expected_inventory": {"x": 1}}),
        ({"queried_skus": ["x"], "queried_inventory": {"x": 999}, "tool_call_count": 3},
         {"expected_must_have_skus": ["x"], "expected_inventory": {"x": 1}}),
    ]
    for pred, gold in cases:
        s = M.training_metric(pred, gold)
        assert 0.0 <= s <= 1.0


def test_training_metric_weights() -> None:
    """0.6 r + 0.3 a + 0.1 s — verify the weights numerically."""
    pred = {
        "queried_skus": ["a", "b"],
        "queried_inventory": {"a": 10, "b": 99},  # a right, b wrong → acc 0.5
        "tool_call_count": 4,
    }
    gold = {"expected_must_have_skus": ["a", "b"], "expected_inventory": {"a": 10, "b": 20}}
    M.set_step_cap(8)
    # r=1.0, a=0.5, steps=4 → s=0.5
    expected = 0.6 * 1.0 + 0.3 * 0.5 + 0.1 * 0.5
    assert M.training_metric(pred, gold) == pytest.approx(expected)


# ---------- reporting_metric ----------

def test_reporting_metric_returns_full_dict() -> None:
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 2,
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    rep = M.reporting_metric(pred, gold)
    assert set(rep) == {"recall", "accuracy", "steps", "steps_score", "training_score"}
    assert rep["recall"] == 1.0
    assert rep["accuracy"] == 1.0
    assert rep["steps"] == 2
