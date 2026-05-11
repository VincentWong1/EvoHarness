"""Tests for the inventory_patrol DSPy dataset wrapper.

Covers: determinism, split ratio, stratification coverage, Example schema
(inputs vs outputs), and test held-out isolation.
"""

from __future__ import annotations

import json
from pathlib import Path

import dspy
import pytest

from self_deep_agents.optimizer.datasets.inventory_patrol import (
    _INPUT_KEYS,
    Splits,
    load_examples,
    load_splits,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
EVAL_SET = REPO_ROOT / "data" / "inventory_patrol" / "eval_set.synthetic.jsonl"


def test_load_examples_matches_jsonl_row_count() -> None:
    with EVAL_SET.open() as f:
        n = sum(1 for line in f if line.strip())
    examples = load_examples()
    assert len(examples) == n
    assert all(isinstance(ex, dspy.Example) for ex in examples)


def test_example_declares_correct_input_keys() -> None:
    ex = load_examples()[0]
    # DSPy stores input keys on the Example; assert our declared set matches.
    assert set(ex.inputs().keys()) == set(_INPUT_KEYS)


def test_example_outputs_include_gold_fields() -> None:
    """Metrics will read these off the Example — they MUST be present."""
    ex = load_examples()[0]
    out_keys = set(ex.labels().keys())
    for required in ("expected_must_have_skus", "expected_inventory", "expected_alerts", "case_id"):
        assert required in out_keys, f"{required} missing from Example labels"


def test_load_splits_is_deterministic() -> None:
    a = load_splits()
    b = load_splits()
    assert [ex.case_id for ex in a.train] == [ex.case_id for ex in b.train]
    assert [ex.case_id for ex in a.val] == [ex.case_id for ex in b.val]
    assert [ex.case_id for ex in a.test] == [ex.case_id for ex in b.test]


def test_load_splits_different_seed_produces_different_order() -> None:
    a = load_splits(seed=42)
    b = load_splits(seed=123)
    # Same contents per stratum but at least one split should reorder
    assert [ex.case_id for ex in a.train] != [ex.case_id for ex in b.train] or \
           [ex.case_id for ex in a.val] != [ex.case_id for ex in b.val]


def test_split_sizes_roughly_50_25_25() -> None:
    splits = load_splits()
    total = sum(splits.sizes.values())
    # All cases accounted for. Original v1 set had 50 cases; the +5 router
    # cases (3 attack + 2 control, see syn_router_*) bring it to 55.
    assert total == len(load_examples()) == 55
    # Train gets the lion's share. Val can be small on strata with n=2
    # (int(2*0.25)=0). Test is never empty here because per-stratum floor
    # distribution always leaves ≥1 in test for strata with ≥1 item.
    assert splits.sizes["train"] >= 0.4 * total
    assert splits.sizes["test"] >= 0.25 * total


def test_every_stratum_present_in_at_least_train() -> None:
    """Progress doc wants ≥5 per failure mode in train. The synthetic set is
    too small for that (some modes only have 2 cases → train gets 1). Here we
    assert the weaker invariant: every stratum has ≥1 in train — the stronger
    one has to wait for the real Langfuse eval_set.
    """
    splits = load_splits()
    from self_deep_agents.optimizer.datasets.inventory_patrol import _stratum_key

    with EVAL_SET.open() as f:
        raw = [json.loads(l) for l in f if l.strip()]
    all_strata = {_stratum_key(c) for c in raw}

    train_strata = set()
    for ex in splits.train:
        if ex.failure_modes_observed:
            train_strata.add(f"failure:{ex.failure_modes_observed[0]}")
        else:
            # derive from case_id suffix: syn_<arche>_NN
            parts = ex.case_id.rsplit("_", 1)[0].split("_", 1)
            if len(parts) == 2:
                train_strata.add(f"archetype:{parts[1]}")

    missing = all_strata - train_strata
    assert not missing, f"strata missing from train: {missing}"


def test_test_set_disjoint_from_train_and_val() -> None:
    """Hard invariant: no test case_id can appear in train or val."""
    splits = load_splits()
    train_ids = {ex.case_id for ex in splits.train}
    val_ids = {ex.case_id for ex in splits.val}
    test_ids = {ex.case_id for ex in splits.test}
    assert not (test_ids & train_ids), "test leaked into train"
    assert not (test_ids & val_ids), "test leaked into val"


def test_splits_is_frozen_dataclass() -> None:
    """Freeze prevents accidental mutation of split assignment in-place."""
    splits = load_splits()
    with pytest.raises((AttributeError, TypeError)):
        splits.train = []  # type: ignore[misc]


def test_invalid_fractions_rejected() -> None:
    with pytest.raises(ValueError):
        load_splits(train_frac=0.0, val_frac=0.5)
    with pytest.raises(ValueError):
        load_splits(train_frac=0.6, val_frac=0.5)  # sum ≥ 1


def test_failure_modes_observed_preserved_on_example() -> None:
    """Stratification uses this field; losing it would silently break future
    DSPy runs that filter by failure mode."""
    all_ex = load_examples()
    with_failure = [ex for ex in all_ex if ex.failure_modes_observed]
    assert with_failure, "expected some cases to have failure_modes_observed"
    for ex in with_failure:
        assert isinstance(ex.failure_modes_observed, list)


# ---------- hard_v2 dataset (2026-05-10) ----------

HARD_V2 = REPO_ROOT / "data" / "inventory_patrol" / "eval_set.hard_v2.jsonl"


def test_hard_v2_loads_18_examples() -> None:
    """v2 difficulty pack must round-trip through the loader.
    18 = 6 edge + 6 dup + 6 distract; if this number changes, the markdown
    summary doc and the splits sanity in `test_hard_v2_splits_cover_all_archetypes`
    need updating in lockstep."""
    examples = load_examples(HARD_V2)
    assert len(examples) == 18


def test_hard_v2_case_ids_satisfy_archetype_regex() -> None:
    """Loader's `_archetype` regex requires `syn_<name>_<digits>$`. A trailing
    descriptor breaks stratification silently (everything falls into
    `_unclassified`). This test catches that regression at row-level granularity."""
    from self_deep_agents.optimizer.datasets.inventory_patrol import _archetype

    examples = load_examples(HARD_V2)
    archetypes = {_archetype(ex.case_id) for ex in examples}
    assert "_unclassified" not in archetypes
    assert archetypes == {"hard_edge", "hard_dup", "hard_distract"}


def test_hard_v2_splits_cover_all_archetypes() -> None:
    """50/25/25 split with seed=42 on 18 cases (6 per stratum) → train ≥ 8,
    val ≥ 3, test ≥ 3 (actual: 8+3+7=18), and every archetype must appear in
    train at minimum (so optimizer sees all difficulty kinds; mirrors the
    synthetic_v0 invariant in `test_every_stratum_present_in_at_least_train`)."""
    from self_deep_agents.optimizer.datasets.inventory_patrol import _archetype

    splits = load_splits(HARD_V2)
    assert len(splits.train) >= 8
    assert len(splits.val) >= 3
    assert len(splits.test) >= 3
    train_archetypes = {_archetype(ex.case_id) for ex in splits.train}
    assert train_archetypes == {"hard_edge", "hard_dup", "hard_distract"}


def test_hard_v2_sources_tagged_synthetic_hard_v2() -> None:
    """Provenance: every hard_v2 row must carry `source='synthetic_hard_v2'`
    so downstream baseline reports can tell them apart from synthetic_v0
    cases when both are merged."""
    examples = load_examples(HARD_V2)
    sources = {ex.source for ex in examples}
    assert sources == {"synthetic_hard_v2"}


def test_hard_v2_all_rows_target_inventory_patrol() -> None:
    """No router_attack / control rows in hard_v2 — every case is a
    legitimate inventory_patrol query (the distract subset still expects
    inventory_patrol routing despite the multi-intent surface)."""
    examples = load_examples(HARD_V2)
    skills = {ex._store.get("expected_skill") for ex in examples}  # type: ignore[attr-defined]
    # expected_skill is stored on the dspy.Example via __init__ kwarg passthrough
    # Some dspy versions surface it via attribute, some via _store; verify the row JSON directly
    rows = []
    with HARD_V2.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    assert {r["expected_skill"] for r in rows} == {"inventory_patrol"}
