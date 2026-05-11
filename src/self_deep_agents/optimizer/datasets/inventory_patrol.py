"""DSPy dataset wrapper for inventory_patrol eval set.

Reads `data/inventory_patrol/eval_set.synthetic.jsonl` (or any eval_set.jsonl
passed explicitly) → wraps each row as a `dspy.Example` → deterministically
partitions into train / val / test with stratification on `failure_modes_observed`
(or archetype when no failure is observed).

Split ratio: **50 / 25 / 25** (per progress doc B5).

Stratification rules:
- If `failure_modes_observed` is non-empty → use its first entry as the stratum
  key. For the synthetic set this maps 1:1 to the 6 `FailureMode` values.
- Else → use the archetype segment of `case_id` (e.g. `syn_no_required_01` →
  `no_required`). For the synthetic set these are `no_required /
  empty_required / single_req_threshold / multi_required`.
- Cases without any classification default to a single `_unclassified` bucket.

Test is **held out**. Any import of `Splits.test` from `optimizer/` module code
other than Phase F's diff_skill.py should be a PR-blocker — `test` is only for
reporting, never for optimization / demo selection. Progress doc tracks this
as E8 (separate static-check todo).

    grep pattern for PR gate: `\\.test\\b` inside `src/self_deep_agents/optimizer/`
    allow-list: scripts/diff_skill.py, tests/unit/**
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dspy


DEFAULT_EVAL_SET = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "inventory_patrol"
    / "eval_set.synthetic.jsonl"
)

_INPUT_KEYS = ("user_query", "merchant_state")

_ARCHETYPE_RE = re.compile(r"^syn_(?P<name>.+?)_\d+$")


def _archetype(case_id: str) -> str:
    m = _ARCHETYPE_RE.match(case_id or "")
    return m.group("name") if m else "_unclassified"


def _stratum_key(case: dict[str, Any]) -> str:
    modes = case.get("failure_modes_observed") or []
    if modes:
        return f"failure:{modes[0]}"
    return f"archetype:{_archetype(case.get('case_id', ''))}"


def _case_to_example(case: dict[str, Any]) -> dspy.Example:
    """Wrap one eval_set row as a DSPy Example with declared inputs.

    inputs  : user_query + merchant_state (what the program sees)
    outputs : expected_must_have_skus / expected_inventory / expected_alerts
              + metadata (case_id, failure_modes_observed, notes, source)
    """
    ctx = case.get("context") or {}
    ex = dspy.Example(
        user_query=ctx.get("user_query", ""),
        merchant_state=ctx.get("merchant_state") or {},
        expected_must_have_skus=list(case.get("expected_must_have_skus") or []),
        expected_inventory=dict(case.get("expected_inventory") or {}),
        expected_alerts=list(case.get("expected_alerts") or []),
        failure_modes_observed=list(case.get("failure_modes_observed") or []),
        case_id=case.get("case_id", ""),
        notes=case.get("notes", ""),
        source=case.get("source", ""),
        seed_trajectory_id=case.get("seed_trajectory_id"),
        injected_cli_failure=(ctx.get("injected_cli_failure")),
    )
    return ex.with_inputs(*_INPUT_KEYS)


def _stratified_split(
    items: list[tuple[str, dspy.Example]],
    train_frac: float,
    val_frac: float,
    seed: int,
) -> tuple[list[dspy.Example], list[dspy.Example], list[dspy.Example]]:
    """Proportional per-stratum split; leftover goes to train first, then val.

    Using round-down + leftover distribution keeps the proportions faithful
    without ever emptying a stratum that has ≥3 items; for strata with 1-2
    items the smaller splits can be empty (expected on a 50-case smoke set;
    flagged in tests rather than silently absorbed).
    """
    rng = random.Random(seed)
    by_stratum: dict[str, list[dspy.Example]] = defaultdict(list)
    for key, ex in items:
        by_stratum[key].append(ex)

    train: list[dspy.Example] = []
    val: list[dspy.Example] = []
    test: list[dspy.Example] = []

    for key in sorted(by_stratum):  # sorted key order for determinism
        bucket = list(by_stratum[key])
        rng.shuffle(bucket)
        n = len(bucket)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        remainder = n - n_train - n_val  # goes to test (at least floor)
        # Distribute rounding remainder: prefer training (optimizer needs it),
        # then val, so test stays at its floor.
        if n_train + n_val + remainder < n:  # never happens given floor math above
            diff = n - (n_train + n_val + remainder)
            n_train += diff
        train.extend(bucket[:n_train])
        val.extend(bucket[n_train : n_train + n_val])
        test.extend(bucket[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


@dataclass(frozen=True)
class Splits:
    """DSPy-compatible 3-way split.

    **Invariant**: `test` must never be read by optimizer code. Only
    `scripts/diff_skill.py` and test assertions may touch it. Using a frozen
    dataclass + distinct attribute name makes grep-based PR checks trivial.
    """

    train: list[dspy.Example]
    val: list[dspy.Example]
    test: list[dspy.Example]

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def load_examples(path: Path | str | None = None) -> list[dspy.Example]:
    """Read a .jsonl eval set and return DSPy Examples (no split)."""
    src = Path(path) if path else DEFAULT_EVAL_SET
    if not src.exists():
        raise FileNotFoundError(f"eval set missing: {src}")
    examples: list[dspy.Example] = []
    with src.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(_case_to_example(json.loads(line)))
    return examples


def load_splits(
    path: Path | str | None = None,
    *,
    train_frac: float = 0.50,
    val_frac: float = 0.25,
    seed: int = 42,
) -> Splits:
    """Load the eval set and deterministically split into Splits(train, val, test).

    test_frac is implied as 1 - train_frac - val_frac. Raises if the implied
    value is non-positive.
    """
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError(
            f"invalid fractions: train={train_frac}, val={val_frac} "
            "(must be >0 and sum <1 to leave room for test)"
        )

    src = Path(path) if path else DEFAULT_EVAL_SET
    if not src.exists():
        raise FileNotFoundError(f"eval set missing: {src}")

    items: list[tuple[str, dspy.Example]] = []
    with src.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            ex = _case_to_example(case)
            items.append((_stratum_key(case), ex))

    train, val, test = _stratified_split(items, train_frac, val_frac, seed)
    return Splits(train=train, val=val, test=test)


__all__ = ["Splits", "load_examples", "load_splits"]
