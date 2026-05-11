"""Smoke tests for optimizer/datasets/framework.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from self_deep_agents.optimizer.datasets import framework as D


@pytest.fixture
def tmp_eval_set(tmp_path: Path) -> Path:
    """12 cases across 3 strata so 50/25/25 split has at least 1 per bucket."""
    cases = []
    for i in range(4):
        cases.append(
            {
                "case_id": f"fake_alpha_{i:02d}",
                "q": f"q-alpha-{i}",
                "want_items": ["a"],
                "want_map": {"a": i},
                "bucket": "alpha",
            }
        )
    for i in range(4):
        cases.append(
            {
                "case_id": f"fake_beta_{i:02d}",
                "q": f"q-beta-{i}",
                "want_items": ["b"],
                "want_map": {"b": i},
                "bucket": "beta",
            }
        )
    for i in range(4):
        cases.append(
            {
                "case_id": f"fake_gamma_{i:02d}",
                "q": f"q-gamma-{i}",
                "want_items": ["c"],
                "want_map": {"c": i},
                "bucket": "gamma",
            }
        )
    p = tmp_path / "eval.jsonl"
    with p.open("w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    return p


def test_load_examples_uses_adapter_inputs_and_gold(fake_adapter, tmp_eval_set):
    examples = D.load_examples(fake_adapter, tmp_eval_set)
    assert len(examples) == 12
    ex = examples[0]
    # inputs declared via with_inputs should include user_query
    assert "user_query" in ex.inputs()
    # gold fields end up on the example
    assert hasattr(ex, "expected_items")
    assert hasattr(ex, "expected_map")
    assert hasattr(ex, "case_id")


def test_load_splits_50_25_25(fake_adapter, tmp_eval_set):
    splits = D.load_splits(fake_adapter, tmp_eval_set, seed=42)
    sizes = splits.sizes
    assert sizes["train"] + sizes["val"] + sizes["test"] == 12
    # 50/25/25 of 12 = 6/3/3 (per-stratum: 4*0.5=2, 4*0.25=1, leftover 1 → train)
    assert sizes["train"] == 6
    assert sizes["val"] == 3
    assert sizes["test"] == 3


def test_load_splits_deterministic_under_seed(fake_adapter, tmp_eval_set):
    s1 = D.load_splits(fake_adapter, tmp_eval_set, seed=42)
    s2 = D.load_splits(fake_adapter, tmp_eval_set, seed=42)
    assert [e.case_id for e in s1.train] == [e.case_id for e in s2.train]


def test_load_splits_different_seeds_differ(fake_adapter, tmp_eval_set):
    s1 = D.load_splits(fake_adapter, tmp_eval_set, seed=42)
    s2 = D.load_splits(fake_adapter, tmp_eval_set, seed=99)
    # Unlikely to match in identical order across seeds
    assert [e.case_id for e in s1.train] != [e.case_id for e in s2.train]


def test_load_splits_rejects_invalid_fractions(fake_adapter, tmp_eval_set):
    with pytest.raises(ValueError, match="invalid fractions"):
        D.load_splits(fake_adapter, tmp_eval_set, train_frac=0.7, val_frac=0.4)


def test_no_default_path_raises(fake_adapter):
    with pytest.raises(ValueError, match="no eval set provided"):
        D.load_examples(fake_adapter, None)


def test_missing_path_raises(fake_adapter, tmp_path):
    bogus = tmp_path / "nope.jsonl"
    with pytest.raises(FileNotFoundError, match="eval set missing"):
        D.load_examples(fake_adapter, bogus)
