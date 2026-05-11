"""Tests for inventory_patrol metrics (Phase C).

Verifies: vacuous gold = 1.0, full mismatch = 0, full match = 1, partial credit
is linear, training_metric stays smooth (no hard 0 cutoffs that would collapse
DSPy demo pools), STEP_CAP can be repinned, and the latency_score component
(0.1 of training_metric since 2026-05-09) reads `pred["wall_ms"]` correctly.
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


@pytest.fixture(autouse=True)
def _reset_latency_half_ms():
    """Each test starts with the default LATENCY_HALF_MS."""
    original = M.LATENCY_HALF_MS
    M.LATENCY_HALF_MS = M.LATENCY_HALF_MS_DEFAULT
    yield
    M.LATENCY_HALF_MS = original


@pytest.fixture(autouse=True)
def _reset_efficiency_weights():
    """Each test starts with the default efficiency weights (0.7, 0.3)."""
    orig_s = M.EFFICIENCY_STEPS_W
    orig_l = M.EFFICIENCY_LATENCY_W
    M.EFFICIENCY_STEPS_W = M.EFFICIENCY_STEPS_W_DEFAULT
    M.EFFICIENCY_LATENCY_W = M.EFFICIENCY_LATENCY_W_DEFAULT
    yield
    M.EFFICIENCY_STEPS_W = orig_s
    M.EFFICIENCY_LATENCY_W = orig_l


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


# ---------- latency_score ----------

def test_latency_score_zero_wall_is_full_score() -> None:
    assert M.latency_score(0) == 1.0


def test_latency_score_missing_wall_is_full_score() -> None:
    """None / negative / non-numeric → vacuous 1.0 (don't penalize unknown)."""
    assert M.latency_score(None) == 1.0
    assert M.latency_score(-5) == 1.0


def test_latency_score_at_half_is_one_half() -> None:
    M.set_latency_half_ms(8000)
    assert M.latency_score(8000) == pytest.approx(0.5)


def test_latency_score_monotonically_decreasing() -> None:
    M.set_latency_half_ms(8000)
    walls = [0, 500, 2000, 4000, 8000, 16_000, 60_000]
    scores = [M.latency_score(w) for w in walls]
    for a, b in zip(scores, scores[1:]):
        assert a > b
    # Asymptote is 0 but never exactly 0 (gradient preserved).
    assert scores[-1] > 0.0
    assert scores[-1] < 0.2


def test_set_latency_half_ms_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        M.set_latency_half_ms(0)
    with pytest.raises(ValueError):
        M.set_latency_half_ms(-1)


def test_wall_ms_helper_reads_pred_field() -> None:
    assert M.wall_ms({"wall_ms": 7400}) == 7400.0
    assert M.wall_ms({"wall_ms": 7400.5}) == 7400.5
    assert M.wall_ms({}) is None
    assert M.wall_ms({"wall_ms": -1}) is None
    assert M.wall_ms({"wall_ms": "7400"}) is None  # type-strict


# ---------- training_metric ----------

def test_training_metric_full_match_is_one() -> None:
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 0,
        "wall_ms": 0,
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    assert M.training_metric(pred, gold) == pytest.approx(1.0)


def test_training_metric_zero_recall_zero_accuracy_keeps_efficiency_floor() -> None:
    """Smoothness check: even fully-wrong predictions get the efficiency_score floor.

    BootstrapFewShot demo pool would collapse to all 0 if any low-quality
    candidate scored exactly 0. With steps=0 and wall=0 → both sub-scores 1.0,
    efficiency = 1.0, training = 0.1. Keeps a non-zero gradient.
    """
    pred = {
        "queried_skus": [],
        "queried_inventory": {},
        "tool_call_count": 0,
        "wall_ms": 0,
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    score = M.training_metric(pred, gold)
    assert score == pytest.approx(0.1)
    assert score > 0


def test_training_metric_zero_recall_zero_accuracy_missing_wall_still_floors() -> None:
    """Missing wall_ms / tool_call_count must vacuously hit the 0.1 floor.

    Protects MIPROv2 candidates from being killed by an instrumentation bug —
    if either field drops out of the pred, the metric should degrade to the
    vacuous 1.0 sub-score behavior, not collapse to zero.
    """
    pred = {"queried_skus": [], "queried_inventory": {}}
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    assert M.training_metric(pred, gold) == pytest.approx(0.1)


def test_training_metric_in_unit_interval() -> None:
    """All inputs must produce score ∈ [0, 1]."""
    M.set_step_cap(8)
    M.set_latency_half_ms(8000)
    cases = [
        ({"queried_skus": [], "queried_inventory": {}, "tool_call_count": 100, "wall_ms": 50_000},
         {"expected_must_have_skus": ["x"], "expected_inventory": {"x": 1}}),
        ({"queried_skus": ["x"], "queried_inventory": {"x": 1}, "tool_call_count": 0, "wall_ms": 0},
         {"expected_must_have_skus": ["x"], "expected_inventory": {"x": 1}}),
        ({"queried_skus": ["x"], "queried_inventory": {"x": 999}, "tool_call_count": 3, "wall_ms": 4000},
         {"expected_must_have_skus": ["x"], "expected_inventory": {"x": 1}}),
    ]
    for pred, gold in cases:
        s = M.training_metric(pred, gold)
        assert 0.0 <= s <= 1.0


def test_training_metric_weights() -> None:
    """0.6 r + 0.3 a + 0.1 (0.7·steps_score + 0.3·latency_score)."""
    M.set_step_cap(8)
    M.set_latency_half_ms(8000)
    pred = {
        "queried_skus": ["a", "b"],
        "queried_inventory": {"a": 10, "b": 99},  # a right, b wrong → acc 0.5
        "tool_call_count": 4,                     # steps_score = 1 - 4/8 = 0.5
        "wall_ms": 8000,                          # latency_score = 0.5
    }
    gold = {"expected_must_have_skus": ["a", "b"], "expected_inventory": {"a": 10, "b": 20}}
    # efficiency = 0.7·0.5 + 0.3·0.5 = 0.5
    expected = 0.6 * 1.0 + 0.3 * 0.5 + 0.1 * 0.5
    assert M.training_metric(pred, gold) == pytest.approx(expected)


def test_training_metric_rewards_lower_wall_ms() -> None:
    """Faster pred outscores slower pred when r/a/steps are equal —
    latency term must remain the active tiebreaker."""
    M.set_step_cap(8)
    M.set_latency_half_ms(8000)
    base = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 2,
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    fast = {**base, "wall_ms": 4000}
    slow = {**base, "wall_ms": 12000}
    assert M.training_metric(fast, gold) > M.training_metric(slow, gold)


def test_training_metric_rewards_fewer_steps() -> None:
    """Fewer tool calls outscores more when r/a/wall_ms are equal —
    steps_score must remain the dominant efficiency axis (a > b)."""
    M.set_step_cap(8)
    M.set_latency_half_ms(8000)
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    base = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "wall_ms": 5000,
    }
    few = {**base, "tool_call_count": 1}
    many = {**base, "tool_call_count": 6}
    assert M.training_metric(few, gold) > M.training_metric(many, gold)


def test_steps_dominates_latency_when_a_greater_than_b() -> None:
    """At default weights (0.7, 0.3), saving 1 step outweighs saving 4s of wall.

    Concretely: steps 1→2 costs 0.7·(1/8) = 0.0875 in efficiency; while wall
    0→4000 ms (latency_score 1.0→0.667) costs only 0.3·0.333 = 0.10 — they
    are comparable per step. But "halving steps from 4 to 2" (efficiency Δ
    +0.7·0.25 = +0.175) beats "halving wall from 16s to 8s"
    (efficiency Δ +0.3·(0.5−0.333) = +0.05). Encodes "用最少的步数" instruction.
    """
    M.set_step_cap(8)
    M.set_latency_half_ms(8000)
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    base = {"queried_skus": ["a"], "queried_inventory": {"a": 10}}
    # candidate A: half the steps, twice the wall
    cand_a = {**base, "tool_call_count": 2, "wall_ms": 16000}
    # candidate B: twice the steps, half the wall
    cand_b = {**base, "tool_call_count": 4, "wall_ms": 8000}
    assert M.training_metric(cand_a, gold) > M.training_metric(cand_b, gold)


def test_set_efficiency_weights_validates() -> None:
    with pytest.raises(ValueError):
        M.set_efficiency_weights(0.6, 0.3)  # don't sum to 1
    with pytest.raises(ValueError):
        M.set_efficiency_weights(-0.1, 1.1)  # negative
    M.set_efficiency_weights(0.5, 0.5)  # legal
    assert (M.EFFICIENCY_STEPS_W, M.EFFICIENCY_LATENCY_W) == (0.5, 0.5)


def test_efficiency_weights_affect_training_score() -> None:
    """Pinning latency_w=0 reduces efficiency to pure steps_score; flipping
    to steps_w=0 reduces it to pure latency_score. Sanity-checks that the
    composite is actually a convex combination."""
    M.set_step_cap(8)
    M.set_latency_half_ms(8000)
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 2,   # steps_score = 0.75
        "wall_ms": 16000,       # latency_score = 1/(1+2) ≈ 0.333
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    M.set_efficiency_weights(1.0, 0.0)
    pure_steps = M.training_metric(pred, gold)
    M.set_efficiency_weights(0.0, 1.0)
    pure_latency = M.training_metric(pred, gold)
    assert pure_steps > pure_latency  # steps_score 0.75 > latency_score 0.333


# ---------- reporting_metric ----------

def test_reporting_metric_returns_full_dict() -> None:
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 2,
        "wall_ms": 5000,
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    rep = M.reporting_metric(pred, gold)
    assert set(rep) == {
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
    assert rep["wall_ms"] == 5000.0
    # latency_score is the live training term; steps_score is diagnostic only.
    assert 0.0 < rep["latency_score"] < 1.0


def test_reporting_metric_handles_missing_wall_ms() -> None:
    """Pred without wall_ms (e.g. legacy fixtures) must not crash; latency
    falls back to vacuous 1.0 just like training_metric does."""
    pred = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_count": 2,
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    rep = M.reporting_metric(pred, gold)
    assert rep["wall_ms"] is None
    assert rep["latency_score"] == 1.0


# ---------- routing_recall ----------


class TestRoutingRecall:
    def test_correct_route_scores_one(self) -> None:
        pred = {"routed_skill": "inventory_patrol", "routing_failure_mode": None}
        gold = {"expected_skill": "inventory_patrol"}
        assert M.routing_recall(pred, gold) == 1.0

    def test_wrong_route_scores_zero(self) -> None:
        pred = {
            "routed_skill": "merchant_negative_review_handle",
            "routing_failure_mode": "wrong_skill_selected",
        }
        gold = {"expected_skill": "inventory_patrol"}
        assert M.routing_recall(pred, gold) == 0.0

    def test_no_match_scores_zero(self) -> None:
        pred = {"routed_skill": None, "routing_failure_mode": "no_skill_matched"}
        gold = {"expected_skill": "inventory_patrol"}
        assert M.routing_recall(pred, gold) == 0.0

    def test_no_expected_skill_is_vacuous_one(self) -> None:
        pred = {"routed_skill": "anything", "routing_failure_mode": None}
        gold = {"expected_must_have_skus": ["a"]}
        assert M.routing_recall(pred, gold) == 1.0

    def test_router_disabled_is_vacuous_one(self) -> None:
        # Router was not run for this case (both fields None) → don't penalize.
        pred = {"routed_skill": None, "routing_failure_mode": None}
        gold = {"expected_skill": "inventory_patrol"}
        assert M.routing_recall(pred, gold) == 1.0

    def test_routing_recall_not_in_training_metric(self) -> None:
        """training_metric must stay 0.6r+0.3a+0.1s — no routing weight.

        If a future refactor folds routing into training_score, this test will
        catch the regression: the training score shouldn't move when only the
        routing fields change.
        """
        pred_correct = {
            "queried_skus": ["a"],
            "queried_inventory": {"a": 10},
            "tool_call_count": 2,
            "routed_skill": "inventory_patrol",
            "routing_failure_mode": None,
        }
        pred_wrong = {
            **pred_correct,
            "routed_skill": "other_skill",
            "routing_failure_mode": "wrong_skill_selected",
        }
        gold = {
            "expected_must_have_skus": ["a"],
            "expected_inventory": {"a": 10},
            "expected_skill": "inventory_patrol",
        }
        assert M.training_metric(pred_correct, gold) == M.training_metric(pred_wrong, gold)
        # But reporting_metric MUST move on routing_recall
        rep_c = M.reporting_metric(pred_correct, gold)
        rep_w = M.reporting_metric(pred_wrong, gold)
        assert rep_c["routing_recall"] == 1.0
        assert rep_w["routing_recall"] == 0.0
