"""Skill-agnostic metric framework for the v1 pivot.

Design contract (see `optimizer/adapter.py`)
-------------------------------------------
The adapter declares WHICH fields get compared; this module owns HOW they get
compared. Specifically:

- `adapter.recall_fields() -> (gold_field, pred_field)` — set-membership recall
  on the two sequences pulled from those keys.
- `adapter.accuracy_fields() -> (gold_field, pred_field)` — per-key dict match
  on the two mappings.

Everything else (steps_score, latency_score, efficiency_score, routing_recall,
training_metric, reporting_metric, make_routing_gated_metric) is skill-agnostic
arithmetic and lives here as module-level functions.

Why separate `recall_fields()` from the metric (not a method on adapter):
-----------------------------------------------------------------------
Keeps `recall_metric` as a plain `(pred, gold, adapter) -> float` callable.
Code that composes metrics (e.g. `training_metric`) can import them directly;
MIPROv2 binds them via `functools.partial(..., adapter=...)` or via the
`make_routing_gated_metric` closure. No metric-instance threading across the
codebase.

Vacuous-gold convention
-----------------------
Empty gold set / empty gold dict → score 1.0. This matches the inventory_patrol
`no_required` archetype (10 cases expecting "don't alert, don't fail"), and is
the default for any skill where "nothing expected" should not penalize.
"""

from __future__ import annotations

from typing import Any, Callable

from self_deep_agents.optimizer.adapter import SkillAdapter

# --- Pinnable module state -------------------------------------------------
#
# `run_baseline.py` / `optimize_skill.py` call the `set_*` pinners once at
# startup. Pinning mid-run invalidates cross-candidate comparability (same
# caveat as the inventory_patrol original). Defaults below were calibrated
# against the glm-5.1 + router v0.5 baseline.

STEP_CAP_DEFAULT: int = 8
STEP_CAP: int = STEP_CAP_DEFAULT

LATENCY_HALF_MS_DEFAULT: int = 8000
LATENCY_HALF_MS: int = LATENCY_HALF_MS_DEFAULT

EFFICIENCY_STEPS_W_DEFAULT: float = 0.7
EFFICIENCY_LATENCY_W_DEFAULT: float = 0.3
EFFICIENCY_STEPS_W: float = EFFICIENCY_STEPS_W_DEFAULT
EFFICIENCY_LATENCY_W: float = EFFICIENCY_LATENCY_W_DEFAULT


def set_step_cap(value: int) -> None:
    global STEP_CAP
    if value <= 0:
        raise ValueError(f"STEP_CAP must be positive, got {value}")
    STEP_CAP = value


def set_latency_half_ms(value: int | float) -> None:
    global LATENCY_HALF_MS
    if value <= 0:
        raise ValueError(f"LATENCY_HALF_MS must be positive, got {value}")
    LATENCY_HALF_MS = int(value)


def set_efficiency_weights(steps_w: float, latency_w: float) -> None:
    global EFFICIENCY_STEPS_W, EFFICIENCY_LATENCY_W
    if steps_w < 0 or latency_w < 0:
        raise ValueError(
            f"efficiency weights must be non-negative, got "
            f"steps_w={steps_w}, latency_w={latency_w}"
        )
    if abs((steps_w + latency_w) - 1.0) > 1e-6:
        raise ValueError(
            f"efficiency weights must sum to 1.0, got {steps_w + latency_w}"
        )
    EFFICIENCY_STEPS_W = float(steps_w)
    EFFICIENCY_LATENCY_W = float(latency_w)


# --- Domain metrics dispatched via adapter fields --------------------------


def recall_metric(
    pred: dict[str, Any], gold: dict[str, Any], adapter: SkillAdapter
) -> float:
    """Fraction of expected items (from gold[recall_fields[0]]) that appear in
    pred[recall_fields[1]]. Set-membership comparison.

    Vacuous gold (empty / missing) → 1.0.
    """
    gold_field, pred_field = adapter.recall_fields()
    expected = list(gold.get(gold_field) or [])
    if not expected:
        return 1.0
    queried = set(pred.get(pred_field) or [])
    hits = sum(1 for item in expected if item in queried)
    return hits / len(expected)


def accuracy_metric(
    pred: dict[str, Any], gold: dict[str, Any], adapter: SkillAdapter
) -> float:
    """Fraction of overlap keys (between gold[accuracy_fields[0]] and
    pred[accuracy_fields[1]]) whose values match exactly.

    Denominator = |overlap keys|, so SKUs the agent didn't query at all don't
    double-penalize (those are recall misses). Vacuous gold → 1.0.
    """
    gold_field, pred_field = adapter.accuracy_fields()
    expected_map = gold.get(gold_field) or {}
    if not expected_map:
        return 1.0
    pred_map = pred.get(pred_field) or {}
    overlap = [k for k in expected_map if k in pred_map]
    if not overlap:
        return 0.0
    correct = sum(1 for k in overlap if pred_map[k] == expected_map[k])
    return correct / len(overlap)


# --- Efficiency (skill-agnostic: all skills have tool calls + wall time) ---


def tool_call_steps(pred: dict[str, Any]) -> int:
    n = pred.get("tool_call_count")
    if isinstance(n, int) and n >= 0:
        return n
    trace = pred.get("tool_call_trace") or []
    return len(trace)


def steps_score(steps: int) -> float:
    """Linear decay from 1.0 (0 steps) to 0.0 (STEP_CAP steps), saturated at 0."""
    if steps <= 0:
        return 1.0
    return max(0.0, 1.0 - steps / STEP_CAP)


def wall_ms(pred: dict[str, Any]) -> float | None:
    v = pred.get("wall_ms")
    if isinstance(v, (int, float)) and v >= 0:
        return float(v)
    return None


def latency_score(wall_ms_value: int | float | None) -> float:
    """Smooth decay: 1/(1 + wall_ms / LATENCY_HALF_MS).

    None / missing / non-positive → 1.0 (vacuous, matches recall/accuracy
    convention so missing wall_ms doesn't silently depress scores).
    """
    if wall_ms_value is None or wall_ms_value <= 0:
        return 1.0
    half = LATENCY_HALF_MS if LATENCY_HALF_MS > 0 else LATENCY_HALF_MS_DEFAULT
    return 1.0 / (1.0 + wall_ms_value / half)


def efficiency_score(pred: dict[str, Any]) -> float:
    s = steps_score(tool_call_steps(pred))
    l = latency_score(wall_ms(pred))
    return EFFICIENCY_STEPS_W * s + EFFICIENCY_LATENCY_W * l


# --- Composed training target ---------------------------------------------


def training_metric(
    pred: dict[str, Any], gold: dict[str, Any], adapter: SkillAdapter
) -> float:
    """DSPy optimization target: 0.6·recall + 0.3·accuracy + 0.1·efficiency.

    Smooth, in [0, 1]. The 0.1 efficiency floor keeps BootstrapFewShot's demo
    pool non-zero even when recall/accuracy are low, so search doesn't
    degenerate. See `project_inventory_patrol_demos_reversal.md` memory for
    why the latency split exists.
    """
    r = recall_metric(pred, gold, adapter)
    a = accuracy_metric(pred, gold, adapter)
    e = efficiency_score(pred)
    return 0.6 * r + 0.3 * a + 0.1 * e


# --- Routing (adapter-agnostic — reads expected_skill/routed_skill keys) --


def routing_recall(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    """1.0 if router picked gold["expected_skill"], else 0.0.

    Vacuous semantics:
    - No expected_skill in gold → 1.0 (router-agnostic case).
    - Pred has neither routed_skill nor routing_failure_mode → 1.0 (router
      was disabled for this run; don't penalize the skill body for absence).

    Not folded into `training_metric` by design: mixing routing into the DSPy
    target lets the optimizer trade real recall for description rewrites
    (wrong axis for skill-body bootstrapping). Kept standalone so
    `diff_skill.py` can surface routing regressions separately.
    """
    expected = gold.get("expected_skill")
    if not isinstance(expected, str) or not expected:
        return 1.0
    routed = pred.get("routed_skill")
    failure = pred.get("routing_failure_mode")
    if routed is None and failure is None:
        return 1.0
    return 1.0 if routed == expected else 0.0


# --- DSPy-facing gated metric ---------------------------------------------


def make_routing_gated_metric(
    *,
    adapter: SkillAdapter,
    base_metric: Callable[[dict[str, Any], dict[str, Any], SkillAdapter], float]
    | None = None,
    expected_skill: str | None = None,
    gate_threshold: float = 1.0,
) -> Callable[..., float]:
    """Wrap a (pred, gold, adapter)→float metric with a hard routing gate,
    returning a callable consumable by DSPy (`metric(example, pred, trace)`).

    Args:
        adapter: the SkillAdapter — used to pull `expected_skill` default from
            `adapter.name`, and to coerce dspy.Prediction → dict via
            `_pred_to_dict` with the adapter-declared field names.
        base_metric: defaults to `training_metric`. Called only when gate passes.
        expected_skill: router target. Defaults to `adapter.name`.
        gate_threshold: routing_recall floor. Default 1.0 = every case must
            route correctly; anything less is 0.0 (dead for MIPROv2 selection).

    Rationale (why adapter + gate instead of mixing routing into training_metric):
        MIPROv2 would trade SKU recall for description rewrites if routing were
        a soft score term. Hard gate keeps *selection* routing-correct without
        polluting the *score* of otherwise routing-correct candidates.
    """
    if not (0.0 <= gate_threshold <= 1.0):
        raise ValueError(f"gate_threshold must be in [0, 1], got {gate_threshold}")

    resolved_metric = base_metric or training_metric
    resolved_expected = expected_skill or adapter.name

    def gated(example: Any, pred: Any, trace: Any = None) -> float:
        pred_dict = _pred_to_dict(pred, adapter)

        gold: dict[str, Any] = {}
        labels_fn = getattr(example, "labels", None)
        labels_ok = False
        if callable(labels_fn):
            try:
                gold.update(dict(labels_fn()))
                labels_ok = True
            except Exception:
                labels_ok = False
        if not labels_ok:
            try:
                gold.update(dict(example))
            except Exception:
                pass
        gold.setdefault("expected_skill", resolved_expected)

        rr = routing_recall(pred_dict, gold)
        if rr < gate_threshold:
            return 0.0
        return float(resolved_metric(pred_dict, gold, adapter))

    return gated


# --- Coercion helper -------------------------------------------------------


# Keys every skill needs for framework metrics (steps/latency/routing).
# Adapter-specific keys (recall_fields[1], accuracy_fields[1], etc.) get
# union-ed in below.
_FRAMEWORK_PRED_KEYS: tuple[str, ...] = (
    "tool_call_count",
    "tool_call_trace",
    "final_reply",
    "routed_skill",
    "routing_failure_mode",
    "wall_ms",
)


def _pred_to_dict(pred: Any, adapter: SkillAdapter) -> dict[str, Any]:
    """Coerce dspy.Prediction (attribute-bag) or dict into a flat dict the
    (pred, gold, adapter) metrics can read.

    Allowlist = framework keys + the adapter's declared recall/accuracy pred
    fields (so a skill that reads `pred["queried_skus"]` in its recall doesn't
    lose the field to coercion). Unknown shapes fall through as empty dict
    and metrics return 0.0 cleanly instead of raising.
    """
    if isinstance(pred, dict):
        return pred
    _, recall_pred_field = adapter.recall_fields()
    _, accuracy_pred_field = adapter.accuracy_fields()
    allow = set(_FRAMEWORK_PRED_KEYS) | {recall_pred_field, accuracy_pred_field}
    out: dict[str, Any] = {}
    for key in allow:
        if hasattr(pred, key):
            out[key] = getattr(pred, key)
    return out


# --- Per-case reporting ---------------------------------------------------


def reporting_metric(
    pred: dict[str, Any], gold: dict[str, Any], adapter: SkillAdapter
) -> dict[str, Any]:
    """Diagnostic bundle consumed by diff_skill.py for the Phase F table.

    Surfaces sub-scores separately so a training_score regression can be
    traced to steps vs latency vs recall vs accuracy.
    """
    steps = tool_call_steps(pred)
    wall = wall_ms(pred)
    return {
        "recall": recall_metric(pred, gold, adapter),
        "accuracy": accuracy_metric(pred, gold, adapter),
        "steps": steps,
        "steps_score": steps_score(steps),
        "wall_ms": wall,
        "latency_score": latency_score(wall),
        "efficiency_score": efficiency_score(pred),
        "training_score": training_metric(pred, gold, adapter),
        "routing_recall": routing_recall(pred, gold),
    }
