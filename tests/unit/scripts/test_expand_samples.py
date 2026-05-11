"""Tests for `scripts/expand_samples.py` — generic adapter-driven expander.

Strategy: load the script as a module, exercise the resolver / perturbers /
expand() driver against both inventory_patrol seeds (real adapter) and a
FakeAdapter (locks in adapter-driven dispatch).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from self_deep_agents.optimizer.adapter import ExpansionDim

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "expand_samples.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("expand_samples", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["expand_samples"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def exp_mod():
    return _load_module()


# ---------------------------------------------------------------------------
# CLI / argparse
# ---------------------------------------------------------------------------


def test_module_exposes_expected_symbols(exp_mod) -> None:
    for sym in ("expand", "_resolve_targets", "_apply_dim", "_parse_args", "main"):
        assert hasattr(exp_mod, sym), f"missing {sym}"


def test_argparse_requires_skill_seeds_output_n(exp_mod, tmp_path) -> None:
    with pytest.raises(SystemExit):
        exp_mod._parse_args([])
    with pytest.raises(SystemExit):
        exp_mod._parse_args(["--skill-name", "inventory_patrol"])


# ---------------------------------------------------------------------------
# Field-path resolver
# ---------------------------------------------------------------------------


def test_resolve_targets_simple_dotted(exp_mod) -> None:
    root = {"a": {"b": {"c": 42}}}
    targets = exp_mod._resolve_targets(root, "a.b.c")
    assert len(targets) == 1
    parent, key = targets[0]
    assert parent["c"] == 42 and key == "c"


def test_resolve_targets_star_branches(exp_mod) -> None:
    root = {"a": {"b": [{"c": 1}, {"c": 2}, {"c": 3}]}}
    targets = exp_mod._resolve_targets(root, "a.b[*].c")
    assert len(targets) == 3
    for parent, key in targets:
        assert key == "c"
    # Mutate via resolved handles.
    for parent, key in targets:
        parent[key] = 99
    assert [item["c"] for item in root["a"]["b"]] == [99, 99, 99]


def test_resolve_targets_missing_path_yields_empty(exp_mod) -> None:
    root = {"a": {}}
    assert exp_mod._resolve_targets(root, "a.b.c") == []
    assert exp_mod._resolve_targets(root, "a.x[*].y") == []


def test_resolve_targets_path_terminates_at_list(exp_mod) -> None:
    """Path ending in [*] addresses the list itself (for list_length perturber)."""
    root = {"a": {"items": [1, 2, 3]}}
    targets = exp_mod._resolve_targets(root, "a.items[*]")
    assert len(targets) == 1
    parent, key = targets[0]
    assert parent[key] == [1, 2, 3]


# ---------------------------------------------------------------------------
# Perturbers
# ---------------------------------------------------------------------------


def test_numeric_perturber_int_range(exp_mod) -> None:
    import random
    rng = random.Random(7)
    parent = {"x": 0}
    dim = ExpansionDim(field_path="x", perturber="numeric_range", range=(1, 10))
    assert exp_mod._perturb_numeric(parent, "x", dim, rng) is True
    assert isinstance(parent["x"], int)
    assert 1 <= parent["x"] <= 10


def test_numeric_perturber_float_range(exp_mod) -> None:
    import random
    rng = random.Random(7)
    parent = {"x": 0.0}
    dim = ExpansionDim(field_path="x", perturber="numeric_range", range=(0.0, 1.0))
    exp_mod._perturb_numeric(parent, "x", dim, rng)
    assert isinstance(parent["x"], float)
    assert 0.0 <= parent["x"] <= 1.0


def test_categorical_perturber(exp_mod) -> None:
    import random
    rng = random.Random(7)
    parent = {"x": "old"}
    dim = ExpansionDim(field_path="x", perturber="categorical", pool=("a", "b", "c"))
    exp_mod._perturb_categorical(parent, "x", dim, rng)
    assert parent["x"] in {"a", "b", "c"}


def test_list_length_perturber_grows(exp_mod) -> None:
    import random
    rng = random.Random(0)  # produces upper end first
    parent = {"items": [{"v": 1}]}
    dim = ExpansionDim(field_path="items", perturber="list_length", range=(5, 5))
    exp_mod._perturb_list_length(parent, "items", dim, rng)
    assert len(parent["items"]) == 5
    # Extras are deepcopied, not aliased.
    parent["items"][0]["v"] = 999
    assert parent["items"][1]["v"] == 1


def test_list_length_perturber_shrinks(exp_mod) -> None:
    import random
    rng = random.Random(0)
    parent = {"items": [1, 2, 3, 4, 5]}
    dim = ExpansionDim(field_path="items", perturber="list_length", range=(2, 2))
    exp_mod._perturb_list_length(parent, "items", dim, rng)
    assert parent["items"] == [1, 2]


def test_list_length_perturber_empty_to_target(exp_mod) -> None:
    import random
    rng = random.Random(0)
    parent = {"items": []}
    dim = ExpansionDim(field_path="items", perturber="list_length", range=(3, 3))
    exp_mod._perturb_list_length(parent, "items", dim, rng)
    assert parent["items"] == [{}, {}, {}]


# ---------------------------------------------------------------------------
# expand() — adapter-driven dispatch
# ---------------------------------------------------------------------------


class _FakeAdapter:
    """Minimal SkillAdapter for testing the expander's dispatch path.

    Declares one numeric_range axis; implements recompute_gold by mirroring
    the perturbed value into expected_X. Used to verify the expander calls
    adapter.expansion_dimensions() AND adapter.recompute_gold() in order.
    """

    @property
    def name(self) -> str:
        return "fake"

    def expansion_dimensions(self) -> list[ExpansionDim]:
        return [
            ExpansionDim(
                field_path="payload.value",
                perturber="numeric_range",
                range=(100, 100),  # deterministic: always 100
            )
        ]

    def recompute_gold(self, case: dict[str, Any]) -> dict[str, Any]:
        new = dict(case)
        new["expected_value"] = case.get("payload", {}).get("value")
        return new


def test_expand_calls_adapter_dimensions_and_recompute(exp_mod) -> None:
    seeds = [{"case_id": "fake_01", "payload": {"value": 0}}]
    out = exp_mod.expand(adapter=_FakeAdapter(), seeds=seeds, n=3, seed=1)
    assert len(out) == 3
    for case in out:
        # Perturbation: value forced to 100.
        assert case["payload"]["value"] == 100
        # recompute_gold mirrored it.
        assert case["expected_value"] == 100
        # Provenance stamped.
        assert case["_expansion_provenance"]["seed_case_id"] == "fake_01"
        assert case["case_id"].startswith("fake_01__exp")


def test_expand_no_dimensions_returns_seeds_verbatim(exp_mod) -> None:
    class _NoDimAdapter:
        @property
        def name(self) -> str: return "nodim"
        def expansion_dimensions(self) -> list[ExpansionDim]: return []
        def recompute_gold(self, case: dict[str, Any]) -> dict[str, Any]: return case
    seeds = [{"case_id": f"x_{i}", "v": i} for i in range(3)]
    out = exp_mod.expand(adapter=_NoDimAdapter(), seeds=seeds, n=2, seed=1)
    assert len(out) == 2
    # No provenance stamped (verbatim path).
    assert "_expansion_provenance" not in out[0]


def test_expand_raises_on_no_seeds(exp_mod) -> None:
    with pytest.raises(ValueError, match="no seeds"):
        exp_mod.expand(adapter=_FakeAdapter(), seeds=[], n=1, seed=1)


def test_expand_provenance_records_axes_actually_applied(exp_mod) -> None:
    """If a sampled axis resolves to no targets in this seed, it should NOT
    appear in axes_mutated (the expander records what actually changed)."""

    class _PartialAdapter:
        @property
        def name(self) -> str: return "partial"
        def expansion_dimensions(self) -> list[ExpansionDim]:
            return [
                # Hits.
                ExpansionDim(field_path="a.b", perturber="numeric_range", range=(1, 1)),
                # Misses (no `missing.path` in seed).
                ExpansionDim(field_path="missing.path", perturber="numeric_range", range=(1, 1)),
            ]
        def recompute_gold(self, case): return case

    seeds = [{"case_id": "p_01", "a": {"b": 0}}]
    out = exp_mod.expand(
        adapter=_PartialAdapter(), seeds=seeds, n=1, seed=1, dims_per_case=2
    )
    axes = out[0]["_expansion_provenance"]["axes_mutated"]
    assert "a.b" in axes
    assert "missing.path" not in axes


# ---------------------------------------------------------------------------
# End-to-end with real inventory_patrol adapter
# ---------------------------------------------------------------------------


def test_expand_inventory_patrol_seed_produces_consistent_gold(exp_mod, tmp_path) -> None:
    """Using a real inventory_patrol seed: perturb stock, verify
    expected_inventory + expected_alerts get re-derived to match the new
    stock value."""
    from self_deep_agents.adapters import get_adapter

    seed_case = {
        "case_id": "syn_single_req_threshold_seed",
        "context": {
            "user_query": "巡检",
            "merchant_state": {
                "groups": [
                    {
                        "groupGlobalId": "gr1",
                        "categoryName": "必选品",
                        "categoryMode": "REQUIRED",
                        "skus": [
                            {"skuName": "酱料包", "stock": 500, "maxStock": 1000},
                        ],
                    }
                ]
            },
        },
        "expected_must_have_skus": ["酱料包"],
        "expected_inventory": {"酱料包": 500},
        "expected_alerts": [],
        "failure_modes_observed": [],
    }
    adapter = get_adapter("inventory_patrol")
    # Force-pick the stock dim by giving a fixed seed and bumping dims_per_case.
    out = exp_mod.expand(
        adapter=adapter, seeds=[seed_case], n=20, seed=42, dims_per_case=5
    )
    # At least one expanded case should have stock-mutated (we picked all 5
    # dims, including stock); verify gold internal consistency for those.
    stock_mutated = [
        c for c in out
        if "context.merchant_state.groups[*].skus[*].stock"
        in c["_expansion_provenance"]["axes_mutated"]
    ]
    assert len(stock_mutated) > 0, "stock dim should have been picked at least once"
    for c in stock_mutated:
        # Internal consistency check: every required-group SKU in the payload
        # should appear in expected_inventory with a matching stock value
        # (last write wins on dup names — mirror that behavior in the check).
        from self_deep_agents.adapters.inventory_patrol.recompute_gold import (
            _required_skus,
        )
        ms = c["context"]["merchant_state"]
        sku_dict: dict[str, object] = {}
        for s in _required_skus(ms):
            name = s.get("skuName")
            if isinstance(name, str):
                sku_dict[name] = s.get("stock")
        assert c["expected_inventory"] == sku_dict


def test_cli_end_to_end_writes_jsonl(exp_mod, tmp_path) -> None:
    """Smoke: run main() on a tiny seed file, validate output."""
    seeds_path = tmp_path / "seeds.jsonl"
    seeds = [
        {
            "case_id": "syn_smoke_01",
            "context": {
                "user_query": "x",
                "merchant_state": {
                    "groups": [
                        {
                            "categoryMode": "REQUIRED",
                            "skus": [{"skuName": "a", "stock": 50, "maxStock": 100}],
                        }
                    ]
                },
            },
            "expected_must_have_skus": ["a"],
            "expected_inventory": {"a": 50},
            "expected_alerts": [{"skuName": "a", "stock": 50, "maxStock": 100}],
            "failure_modes_observed": [],
        }
    ]
    seeds_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in seeds), encoding="utf-8"
    )
    out_path = tmp_path / "expanded.jsonl"
    rc = exp_mod.main(
        [
            "--skill-name", "inventory_patrol",
            "--seed-cases", str(seeds_path),
            "--output", str(out_path),
            "--n", "5",
            "--seed", "0",
            "--log-level", "WARNING",
        ]
    )
    assert rc == 0
    out_lines = out_path.read_text(encoding="utf-8").strip().split("\n")
    assert len(out_lines) == 5
    for line in out_lines:
        case = json.loads(line)
        assert case["case_id"].startswith("syn_smoke_01__exp")
        assert "_expansion_provenance" in case
