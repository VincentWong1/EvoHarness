"""Metrics for inventory_patrol skill optimization (Phase C).

All metrics are pure functions over (pred, gold). Pred shape (from runner):
    {
        "queried_skus": [<sku_name>, ...],          # what the agent actually checked
        "queried_inventory": {<sku_name>: <stock>},  # values it pulled (None allowed)
        "tool_call_count": int,
        "tool_call_trace": [...],                    # for debugging only
        "wall_ms": int | float,                      # answer-generation wall time
    }

Gold shape (from eval_set.jsonl):
    {
        "expected_must_have_skus": [<sku_name>, ...],
        "expected_inventory": {<sku_name>: <stock_or_null>},
        ...
    }

Design notes (per progress doc Phase C, with 2026-05-10 efficiency change):
- training_metric is a smooth weighted sum (0.6 r + 0.3 a + 0.1 e) with no
  hard cutoffs. Hard cutoffs collapse the BootstrapFewShot demo pool to all
  zeros early in search → search degenerates.
- The 0.1 efficiency term is `efficiency_score(pred)` =
      EFFICIENCY_STEPS_W · steps_score(tool_call_count)
    + EFFICIENCY_LATENCY_W · latency_score(wall_ms)
  with default weights (0.7, 0.3) summing to 1.0. Rationale: steps is the
  primary correctness/cost signal (fewer tool calls = better plan); latency
  is the secondary tiebreaker that distinguishes candidates whose tool_call
  trace is identical but whose prompt length / decode time differs (this is
  the v0.5→v1 plateau-breaker — see project memory
  `project_inventory_patrol_demos_reversal.md`).
- The earlier (2026-05-09) latency-only formulation collapsed the steps
  signal completely; the (2026-05-10) split keeps both axes live with
  steps weighted higher per user instruction "用最少的步数成功完成任务".
- LATENCY_HALF_MS is a module-level constant frozen at baseline_median once
  Phase E run_baseline.py runs. Until then it defaults to LATENCY_HALF_MS_DEFAULT
  (≈ glm-5.1 v0.5 baseline median); metric stays usable for unit tests/smoke runs.
- STEP_CAP same convention.
- Empty gold sets return *vacuously true* scores (1.0). This matches the
  "no REQUIRED group → don't alert, don't fail" intuition (eval_set archetype
  `no_required` has 10 such cases).
"""

from __future__ import annotations

from typing import Any, Callable

# Default until Phase E baseline pins it. `set_step_cap` flips it to the real
# baseline median × 2 from `scripts/run_baseline.py`. Retained for diagnostic
# `steps_score` only — no longer in `training_metric`.
STEP_CAP_DEFAULT: int = 8
STEP_CAP: int = STEP_CAP_DEFAULT

# Half-life of the latency decay (`latency_score(wall_ms) = 1/(1+wall/half)`).
# Default 8000 ms ≈ glm-5.1 + router v0.5 baseline median (~7.4s, see
# project_inventory_patrol_demos_reversal memory). `set_latency_half_ms` lets
# run_baseline pin it to the actual measured median once available.
LATENCY_HALF_MS_DEFAULT: int = 8000
LATENCY_HALF_MS: int = LATENCY_HALF_MS_DEFAULT

# efficiency_score = STEPS_W · steps_score + LATENCY_W · latency_score.
# Defaults sum to 1.0 with steps_w > latency_w per user instruction
# (用最少的步数成功完成任务 — steps 主导, latency 做 tiebreaker).
EFFICIENCY_STEPS_W_DEFAULT: float = 0.7
EFFICIENCY_LATENCY_W_DEFAULT: float = 0.3
EFFICIENCY_STEPS_W: float = EFFICIENCY_STEPS_W_DEFAULT
EFFICIENCY_LATENCY_W: float = EFFICIENCY_LATENCY_W_DEFAULT


def set_step_cap(value: int) -> None:
    """Pin STEP_CAP to a frozen baseline value. Called once by run_baseline.py.

    Idempotent: passing the same value twice is fine. Caller is responsible
    for not mutating it across an optimization run (per Phase C invariant).
    """
    global STEP_CAP
    if value <= 0:
        raise ValueError(f"STEP_CAP must be positive, got {value}")
    STEP_CAP = value


def set_latency_half_ms(value: int | float) -> None:
    """Pin LATENCY_HALF_MS to a frozen baseline value (e.g. v0.5 wall median).

    Idempotent. Same constancy invariant as set_step_cap: caller must not flip
    it mid-optimization, otherwise scores across trials are not comparable.
    """
    global LATENCY_HALF_MS
    if value <= 0:
        raise ValueError(f"LATENCY_HALF_MS must be positive, got {value}")
    LATENCY_HALF_MS = int(value)


def set_efficiency_weights(steps_w: float, latency_w: float) -> None:
    """Pin the (steps, latency) split inside `efficiency_score`.

    Both weights must be ≥ 0 and sum to 1.0 (within 1e-6). Caller is
    responsible for keeping `steps_w >= latency_w` if they want to preserve
    the "steps dominates" semantics — the function does NOT enforce that
    invariant (some experiments may want the opposite ordering).
    """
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
    """Smooth tool-call proxy: 1.0 at 0 steps, linearly down to 0 at STEP_CAP.

    Saturated at 0 below STEP_CAP (no negative scores). Retained only for
    `reporting_metric` diagnostics; no longer in `training_metric` (replaced
    by `latency_score`).
    """
    if steps <= 0:
        return 1.0
    return max(0.0, 1.0 - steps / STEP_CAP)


def wall_ms(pred: dict[str, Any]) -> float | None:
    """Answer-generation wall time in milliseconds, or None if unavailable.

    Reads `pred["wall_ms"]`. Negative / non-numeric values are treated as
    missing (returns None) so `latency_score` falls back to its 1.0 vacuous
    default rather than producing a NaN.
    """
    v = pred.get("wall_ms")
    if isinstance(v, (int, float)) and v >= 0:
        return float(v)
    return None


def latency_score(wall_ms_value: int | float | None) -> float:
    """Smooth decay over wall-clock answer-generation time.

        score = 1 / (1 + wall_ms / LATENCY_HALF_MS)

    Properties:
    - 1.0 at wall_ms = 0 (and at None / missing — vacuous, matches recall/accuracy)
    - 0.5 at wall_ms = LATENCY_HALF_MS
    - asymptotically 0; never exactly 0 (preserves DSPy demo-pool gradient,
      same smoothness rationale as the old `steps_score` floor).
    - monotonically decreasing in wall_ms — faster = better.
    """
    if wall_ms_value is None or wall_ms_value <= 0:
        return 1.0
    half = LATENCY_HALF_MS if LATENCY_HALF_MS > 0 else LATENCY_HALF_MS_DEFAULT
    return 1.0 / (1.0 + wall_ms_value / half)


def efficiency_score(pred: dict[str, Any]) -> float:
    """Combined steps + latency efficiency proxy.

        efficiency = STEPS_W · steps_score(tool_call_count)
                   + LATENCY_W · latency_score(wall_ms)

    Defaults (0.7, 0.3) sum to 1.0 with steps_w > latency_w so that:
    - "fewer tool calls" is the primary axis MIPROv2 optimizes
    - "lower wall_ms" is a tiebreaker that distinguishes candidates whose
      steps are identical but whose prompt-length / decode time differs
      (the demos-reversal plateau breaker)
    """
    s = steps_score(tool_call_steps(pred))
    l = latency_score(wall_ms(pred))
    return EFFICIENCY_STEPS_W * s + EFFICIENCY_LATENCY_W * l


def training_metric(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    """DSPy optimization target. 0.6 recall + 0.3 accuracy + 0.1 efficiency.

    Smooth, no hard cutoffs. Always in [0, 1]. The efficiency term combines
    steps_score (primary) and latency_score (tiebreaker) — see
    `efficiency_score` for the split. Missing `wall_ms` falls back to vacuous
    1.0 in latency_score; missing tool_call_count falls back to 0 in
    tool_call_steps. Either way, the 0.1 floor is preserved.
    """
    r = recall_metric(pred, gold)
    a = accuracy_metric(pred, gold)
    e = efficiency_score(pred)
    return 0.6 * r + 0.3 * a + 0.1 * e


def routing_recall(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    """1.0 if the router picked the expected skill, 0.0 otherwise.

    Vacuous semantics:
    - Gold has no `expected_skill` → 1.0 (case is router-agnostic; old 50 cases
      backfilled with `inventory_patrol` won't fall here, but a metric must
      tolerate stripped data).
    - Pred has no `routed_skill` AND no `routing_failure_mode` → 1.0
      (router was disabled for this run; we shouldn't penalize the skill
      for the absence of a router decision).

    Why this metric is *separate* from `recall_metric` and NOT folded into
    `training_score`:
    - Mixing routing-correctness into the DSPy training target would let the
      optimizer trade real SKU-recall for description rewrites, which is the
      wrong axis for skill-body bootstrapping. Routing is a frontmatter
      concern; the body optimizer shouldn't see it as a free knob.
    - Keeping it standalone in `reporting_metric` is enough for diff_skill to
      surface the regression / improvement.
    """
    expected = gold.get("expected_skill")
    if not isinstance(expected, str) or not expected:
        return 1.0
    routed = pred.get("routed_skill")
    failure = pred.get("routing_failure_mode")
    if routed is None and failure is None:
        return 1.0  # router disabled for this run
    return 1.0 if routed == expected else 0.0


def make_routing_gated_metric(
    *,
    base_metric: Callable[[dict[str, Any], dict[str, Any]], float] = training_metric,
    expected_skill: str,
    gate_threshold: float = 1.0,
) -> Callable[..., float]:
    """Wrap a (pred, gold) → float metric with a hard routing-recall gate.

    Returned callable matches DSPy's optimizer signature
    `metric(example, pred, trace=None) -> float`:
      - Pulls gold from `example.labels()` (DSPy `Example` wrapper) merged with
        `{"expected_skill": expected_skill}` (so routing_recall has its target
        even when the eval_set row predates the field).
      - Computes `routing_recall(pred, gold)` against `expected_skill`.
        If it's `< gate_threshold` → returns 0.0 (hard constraint; the
        candidate is dead for MIPROv2 selection).
      - Otherwise calls `base_metric(pred_dict, gold_dict)` and returns it.

    Why this lives outside `training_metric`:
        Mixing routing into training_metric would let MIPROv2 trade real SKU
        recall for description rewrites. The hard gate keeps the *selection*
        of candidates routing-correct without polluting the *score* of
        otherwise routing-correct candidates. See `test_routing_recall_not_in_training_metric`
        and the project memory `project_inventory_patrol_router_baseline.md`.

    Args:
        base_metric: Called only for candidates that pass the gate. Defaults
            to `training_metric` (0.6r + 0.3a + 0.1s).
        expected_skill: The router target (e.g. "inventory_patrol").
        gate_threshold: routing_recall floor. Default 1.0 = "every case must
            route correctly". Lower values let some routing failures through
            (not the design intent for E3 but exposed for future tuning).

    Returns:
        A callable consumable by DSPy `Evaluate(...)` / `MIPROv2(metric=...)`.
    """
    if not (0.0 <= gate_threshold <= 1.0):
        raise ValueError(f"gate_threshold must be in [0, 1], got {gate_threshold}")

    def gated(example: Any, pred: Any, trace: Any = None) -> float:
        # pred can be either a plain dict (from runner) or a dspy.Prediction
        # (from a pure-DSPy program). Coerce both to the dict shape our base
        # metrics expect.
        pred_dict = _pred_to_dict(pred)

        gold: dict[str, Any] = {}
        labels_fn = getattr(example, "labels", None)
        labels_ok = False
        if callable(labels_fn):
            try:
                gold.update(dict(labels_fn()))
                labels_ok = True
            except Exception:
                # `labels()` requires `with_inputs(...)` first; if it wasn't
                # declared, fall back to the full example dict below.
                labels_ok = False
        if not labels_ok:
            try:
                gold.update(dict(example))
            except Exception:
                pass
        gold.setdefault("expected_skill", expected_skill)

        rr = routing_recall(pred_dict, gold)
        if rr < gate_threshold:
            return 0.0
        return float(base_metric(pred_dict, gold))

    return gated


def _pred_to_dict(pred: Any) -> dict[str, Any]:
    """Coerce runner-pred (dict) or dspy.Prediction (object) into a flat dict
    that the (pred, gold) metrics can read. Unknown shapes pass through as
    empty dict so the metric returns 0.0 cleanly rather than raising."""
    if isinstance(pred, dict):
        return pred
    out: dict[str, Any] = {}
    for key in (
        "queried_skus",
        "queried_inventory",
        "alerts",
        "tool_call_count",
        "tool_call_trace",
        "final_reply",
        "routed_skill",
        "routing_failure_mode",
        "wall_ms",
    ):
        if hasattr(pred, key):
            out[key] = getattr(pred, key)
    return out


def reporting_metric(pred: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    """Per-case report dict — consumed by diff_skill.py for the Phase F table.

    Surfaces both individual sub-scores (steps_score, latency_score) and the
    composed `efficiency_score` so diff_skill can show whether a regression is
    coming from steps, latency, or both.
    """
    steps = tool_call_steps(pred)
    wall = wall_ms(pred)
    return {
        "recall": recall_metric(pred, gold),
        "accuracy": accuracy_metric(pred, gold),
        "steps": steps,
        "steps_score": steps_score(steps),
        "wall_ms": wall,
        "latency_score": latency_score(wall),
        "efficiency_score": efficiency_score(pred),
        "training_score": training_metric(pred, gold),
        "routing_recall": routing_recall(pred, gold),
    }
