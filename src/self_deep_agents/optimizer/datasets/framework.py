"""Skill-agnostic dataset loader: jsonl → dspy.Examples → stratified Splits.

Adapter hooks consumed:
- `adapter.extract_inputs(case) -> dict`     → DSPy example inputs (`with_inputs(*inputs.keys())`)
- `adapter.extract_gold(case) -> dict`       → DSPy example labels
- `adapter.stratum_key(case) -> str`         → key for proportional split

Framework-owned:
- 50/25/25 default split via `_stratified_split`
- `Splits` frozen dataclass with the test/train/val invariant
- Per-stratum proportional rounding (rounding remainder goes to train, then val)

**test split invariant (carried over from inventory_patrol)**: `Splits.test`
must never be read by optimizer code. Only `scripts/diff_skill.py` and tests
may touch it. The frozen dataclass + distinct attribute name keeps grep-based
PR checks trivial:

    grep pattern: `\\.test\\b` inside `src/self_deep_agents/optimizer/`
    allow-list: scripts/diff_skill.py, tests/unit/**
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dspy

from self_deep_agents.optimizer.adapter import SkillAdapter


def _case_to_example(case: dict[str, Any], adapter: SkillAdapter) -> dspy.Example:
    """Wrap one eval-set row as dspy.Example using adapter hooks.

    inputs  : whatever `adapter.extract_inputs(case)` returns
    labels  : `adapter.extract_gold(case)` ∪ {case_id, plus any case metadata
              fields the adapter cares about — currently just case_id since
              gold is the canonical truth carrier}
    """
    inputs = adapter.extract_inputs(case)
    gold = adapter.extract_gold(case)
    payload: dict[str, Any] = {**inputs, **gold}
    payload.setdefault("case_id", case.get("case_id", ""))
    ex = dspy.Example(**payload)
    return ex.with_inputs(*inputs.keys())


def _stratified_split(
    items: list[tuple[str, dspy.Example]],
    train_frac: float,
    val_frac: float,
    seed: int,
) -> tuple[list[dspy.Example], list[dspy.Example], list[dspy.Example]]:
    """Proportional per-stratum split. Rounding remainder goes to train first
    then val so test stays at its floor (test is the hold-out — under-fill it
    rather than steal from optimizer-visible splits).

    For strata with 1-2 items the smaller splits can be empty (expected on
    small smoke sets; flagged in tests rather than silently absorbed).
    """
    rng = random.Random(seed)
    by_stratum: dict[str, list[dspy.Example]] = defaultdict(list)
    for key, ex in items:
        by_stratum[key].append(ex)

    train: list[dspy.Example] = []
    val: list[dspy.Example] = []
    test: list[dspy.Example] = []

    for key in sorted(by_stratum):  # deterministic key order
        bucket = list(by_stratum[key])
        rng.shuffle(bucket)
        n = len(bucket)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        remainder = n - n_train - n_val
        if n_train + n_val + remainder < n:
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
    train: list[dspy.Example]
    val: list[dspy.Example]
    test: list[dspy.Example]

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def _resolve_path(adapter: SkillAdapter, path: Path | str | None) -> Path:
    if path is not None:
        return Path(path)
    default = adapter.default_eval_set_path()
    if default is None:
        raise ValueError(
            f"no eval set provided and adapter {adapter.name!r} has no "
            "default_eval_set_path()"
        )
    return default


def load_examples(
    adapter: SkillAdapter, path: Path | str | None = None
) -> list[dspy.Example]:
    """Read a .jsonl eval set and return DSPy Examples (no split)."""
    src = _resolve_path(adapter, path)
    if not src.exists():
        raise FileNotFoundError(f"eval set missing: {src}")
    examples: list[dspy.Example] = []
    with src.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(_case_to_example(json.loads(line), adapter))
    return examples


def load_splits(
    adapter: SkillAdapter,
    path: Path | str | None = None,
    *,
    train_frac: float = 0.50,
    val_frac: float = 0.25,
    seed: int = 42,
) -> Splits:
    """Load eval set and deterministically split into Splits(train, val, test).

    test_frac is implied as 1 - train_frac - val_frac.
    """
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError(
            f"invalid fractions: train={train_frac}, val={val_frac} "
            "(must be >0 and sum <1 to leave room for test)"
        )

    src = _resolve_path(adapter, path)
    if not src.exists():
        raise FileNotFoundError(f"eval set missing: {src}")

    items: list[tuple[str, dspy.Example]] = []
    with src.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            ex = _case_to_example(case, adapter)
            items.append((adapter.stratum_key(case), ex))

    train, val, test = _stratified_split(items, train_frac, val_frac, seed)
    return Splits(train=train, val=val, test=test)


__all__ = ["Splits", "load_examples", "load_splits"]
