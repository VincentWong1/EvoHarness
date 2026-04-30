"""Metrics for inventory_patrol skill optimization (Phase C).

All metrics are pure functions over (pred, gold). Pred shape (from runner):
    {
        "queried_skus": [<sku_name>, ...],          # what the agent actually checked
        "queried_inventory": {<sku_name>: <stock>},  # values it pulled (None allowed)
        "tool_call_count": int,
        "tool_call_trace": [...],                    # for debugging only
    }

Gold shape (from eval_set.jsonl):
    {
        "expected_must_have_skus": [<sku_name>, ...],
        "expected_inventory": {<sku_name>: <stock_or_null>},
        ...
    }

Design notes (per progress doc Phase C):
- training_metric is a smooth weighted sum (0.6 r + 0.3 a + 0.1 s) with no
  hard cutoffs. Hard cutoffs collapse the BootstrapFewShot demo pool to all
  zeros early in search → search degenerates.
- STEP_CAP is a module-level constant frozen at baseline_median × 2 once
  Phase E run_baseline.py runs. Until then it defaults to STEP_CAP_DEFAULT;
  metric stays usable for unit tests and smoke runs.
- Empty gold sets return *vacuously true* scores (1.0). This matches the
  "no REQUIRED group → don't alert, don't fail" intuition (eval_set archetype
  `no_required` has 10 such cases).
"""

from __future__ import annotations

from typing import Any

# Default until Phase E baseline pins it. `set_step_cap` flips it to the real
# baseline median × 2 from `scripts/run_baseline.py`.
STEP_CAP_DEFAULT: int = 8
STEP_CAP: int = STEP_CAP_DEFAULT


def set_step_cap(value: int) -> None:
    """Pin STEP_CAP to a frozen baseline value. Called once by run_baseline.py.

    Idempotent: passing the same value twice is fine. Caller is responsible
    for not mutating it across an optimization run (per Phase C invariant).
    """
    global STEP_CAP
    if value <= 0:
        raise ValueError(f"STEP_CAP must be positive, got {value}")
    STEP_CAP = value


def recall_metric(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    """Fraction of expected must-have SKUs that the agent actually queried.

    Vacuous gold (no expected SKUs) → 1.0. This is intentional: the no_required
    archetype expects the agent to query nothing.
    """
    expected = list(gold.get("expected_must_have_skus", []))
    if not expected:
        return 1.0
    queried = set(pred.get("queried_skus") or [])
    hits = sum(1 for sku in expected if sku in queried)
    return hits / len(expected)


def accuracy_metric(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    """Fraction of expected inventory values that the agent's queried_inventory matches exactly.

    Denominator excludes SKUs the agent didn't query at all (those are recall
    misses, not accuracy misses — counting them twice would double-penalize).

    Vacuous gold → 1.0.
    """
    expected_inv = gold.get("expected_inventory") or {}
    if not expected_inv:
        return 1.0
    pred_inv = pred.get("queried_inventory") or {}
    overlap = [sku for sku in expected_inv if sku in pred_inv]
    if not overlap:
        return 0.0
    correct = sum(1 for sku in overlap if pred_inv[sku] == expected_inv[sku])
    return correct / len(overlap)


def tool_call_steps(pred: dict[str, Any]) -> int:
    """Number of tool calls the agent made for this case."""
    n = pred.get("tool_call_count")
    if isinstance(n, int) and n >= 0:
        return n
    trace = pred.get("tool_call_trace") or []
    return len(trace)


def steps_score(steps: int) -> float:
    """Smooth latency proxy: 1.0 at 0 steps, linearly down to 0 at STEP_CAP.

    Saturated at 0 below STEP_CAP (no negative scores). Smoothness is critical
    for BootstrapFewShot — see module docstring.
    """
    if steps <= 0:
        return 1.0
    return max(0.0, 1.0 - steps / STEP_CAP)


def training_metric(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    """DSPy optimization target. 0.6 recall + 0.3 accuracy + 0.1 steps_score.

    Smooth, no hard cutoffs. Always in [0, 1].
    """
    r = recall_metric(pred, gold)
    a = accuracy_metric(pred, gold)
    s = steps_score(tool_call_steps(pred))
    return 0.6 * r + 0.3 * a + 0.1 * s


def reporting_metric(pred: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    """Per-case report dict — consumed by diff_skill.py for the Phase F table."""
    steps = tool_call_steps(pred)
    return {
        "recall": recall_metric(pred, gold),
        "accuracy": accuracy_metric(pred, gold),
        "steps": steps,
        "steps_score": steps_score(steps),
        "training_score": training_metric(pred, gold),
    }
