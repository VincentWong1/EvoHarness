"""Tests for `scripts/cluster_failure_modes.py`."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "cluster_failure_modes.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("cluster_failure_modes", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["cluster_failure_modes"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cl_mod():
    return _load_module()


class _StubAdapter:
    """Minimal adapter that maps case_id prefix → archetype."""

    @property
    def name(self) -> str:
        return "stub"

    def archetype(self, case_id: str) -> str:
        # syn_<archetype>_<n> → archetype
        parts = case_id.split("_")
        if len(parts) >= 3:
            return parts[1]
        return "unknown"


def _make_report(version: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"version": version, "aggregate": {}, "rows": rows}


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_module_exposes_expected_symbols(cl_mod) -> None:
    for sym in ("cluster", "_parse_args", "main", "_OK_LABELS"):
        assert hasattr(cl_mod, sym), f"missing {sym}"


def test_argparse_requires_skill_baselines_output(cl_mod) -> None:
    with pytest.raises(SystemExit):
        cl_mod._parse_args([])
    with pytest.raises(SystemExit):
        cl_mod._parse_args(["--skill-name", "x"])


# ---------------------------------------------------------------------------
# cluster() core behavior
# ---------------------------------------------------------------------------


def test_cluster_excludes_ok_rows(cl_mod) -> None:
    rows = [
        {"case_id": "syn_alpha_01", "classification": "ok"},
        {"case_id": "syn_alpha_02", "classification": "recall_miss"},
    ]
    out = cl_mod.cluster(adapter=_StubAdapter(), reports=[("v0", _make_report("v0", rows))])
    # Only the failure cluster appears.
    assert len(out["clusters"]) == 1
    cluster = out["clusters"][0]
    assert cluster["classification"] == "recall_miss"
    assert cluster["archetype"] == "alpha"
    assert cluster["case_ids"] == ["syn_alpha_02"]
    # totals reflect both rows.
    assert out["totals_per_version"]["v0"] == {"n": 2, "n_failed": 1}


def test_cluster_excludes_none_classification(cl_mod) -> None:
    rows = [{"case_id": "syn_x_01", "classification": None}]
    out = cl_mod.cluster(adapter=_StubAdapter(), reports=[("v0", _make_report("v0", rows))])
    assert out["clusters"] == []
    assert out["totals_per_version"]["v0"]["n_failed"] == 0


def test_cluster_groups_by_classification_and_archetype(cl_mod) -> None:
    rows = [
        {"case_id": "syn_alpha_01", "classification": "recall_miss"},
        {"case_id": "syn_alpha_02", "classification": "recall_miss"},  # same cluster
        {"case_id": "syn_beta_01", "classification": "recall_miss"},   # diff archetype
        {"case_id": "syn_alpha_03", "classification": "accuracy_miss"},  # diff classification
    ]
    out = cl_mod.cluster(
        adapter=_StubAdapter(), reports=[("v0", _make_report("v0", rows))]
    )
    assert len(out["clusters"]) == 3
    keys = {(c["classification"], c["archetype"]) for c in out["clusters"]}
    assert keys == {
        ("recall_miss", "alpha"),
        ("recall_miss", "beta"),
        ("accuracy_miss", "alpha"),
    }
    # Frequency-sorted: alpha/recall_miss has 2, others 1 → first.
    assert out["clusters"][0]["case_ids"] == ["syn_alpha_01", "syn_alpha_02"]
    assert out["clusters"][0]["frequency"] == 2


def test_cluster_cross_version_consistency(cl_mod) -> None:
    """A case that fails in >=2 versions should set cross_version_consistent=True."""
    v0 = _make_report("v0", [
        {"case_id": "syn_a_01", "classification": "recall_miss"},
        {"case_id": "syn_a_02", "classification": "recall_miss"},
    ])
    v1 = _make_report("v1", [
        {"case_id": "syn_a_01", "classification": "recall_miss"},  # consistent!
        {"case_id": "syn_a_03", "classification": "recall_miss"},  # only in v1
    ])
    out = cl_mod.cluster(adapter=_StubAdapter(), reports=[("v0", v0), ("v1", v1)])
    assert len(out["clusters"]) == 1
    cluster = out["clusters"][0]
    assert cluster["case_ids"] == ["syn_a_01", "syn_a_02", "syn_a_03"]
    assert cluster["cross_version_consistent"] is True
    assert cluster["n_versions_present"] == 2
    assert cluster["by_version"] == {
        "v0": ["syn_a_01", "syn_a_02"],
        "v1": ["syn_a_01", "syn_a_03"],
    }


def test_cluster_not_consistent_when_each_case_only_one_version(cl_mod) -> None:
    """If every failed case appears in exactly one version, NOT consistent."""
    v0 = _make_report("v0", [{"case_id": "syn_a_01", "classification": "recall_miss"}])
    v1 = _make_report("v1", [{"case_id": "syn_a_02", "classification": "recall_miss"}])
    out = cl_mod.cluster(adapter=_StubAdapter(), reports=[("v0", v0), ("v1", v1)])
    cluster = out["clusters"][0]
    assert cluster["case_ids"] == ["syn_a_01", "syn_a_02"]
    assert cluster["n_versions_present"] == 2  # cluster shows up in both versions
    assert cluster["cross_version_consistent"] is False  # but no individual case repeats


def test_cluster_preserves_version_order(cl_mod) -> None:
    out = cl_mod.cluster(
        adapter=_StubAdapter(),
        reports=[
            ("v3", _make_report("v3", [])),
            ("v0", _make_report("v0", [])),
            ("v1", _make_report("v1", [])),
        ],
    )
    assert out["versions"] == ["v3", "v0", "v1"]


def test_cluster_skips_rows_with_invalid_case_id(cl_mod) -> None:
    rows = [
        {"case_id": None, "classification": "recall_miss"},
        {"case_id": 123, "classification": "recall_miss"},
        {"case_id": "syn_a_01", "classification": "recall_miss"},
    ]
    out = cl_mod.cluster(adapter=_StubAdapter(), reports=[("v0", _make_report("v0", rows))])
    assert len(out["clusters"]) == 1
    assert out["clusters"][0]["case_ids"] == ["syn_a_01"]


def test_cluster_falls_back_to_path_stem_when_no_version_field(cl_mod, tmp_path) -> None:
    """If a baseline has no 'version' key, _version_label uses the path stem."""
    # We test the helper directly here.
    report = {"rows": []}  # no version
    label = cl_mod._version_label(report, fallback="baseline_pivot")
    assert label == "baseline_pivot"


# ---------------------------------------------------------------------------
# CLI end-to-end
# ---------------------------------------------------------------------------


def test_cli_writes_taxonomy_json(cl_mod, tmp_path) -> None:
    """Smoke: write 2 baseline JSONs, run main(), check output schema."""
    v0 = _make_report("v0", [
        {"case_id": "syn_threshold_01", "classification": "recall_miss"},
        {"case_id": "syn_threshold_02", "classification": "ok"},
    ])
    v1 = _make_report("v1", [
        {"case_id": "syn_threshold_01", "classification": "recall_miss"},
        {"case_id": "syn_dup_03", "classification": "accuracy_miss"},
    ])
    p0 = tmp_path / "baseline_v0.json"
    p1 = tmp_path / "baseline_v1.json"
    out_path = tmp_path / "taxonomy.json"
    p0.write_text(json.dumps(v0), encoding="utf-8")
    p1.write_text(json.dumps(v1), encoding="utf-8")

    rc = cl_mod.main(
        [
            "--skill-name", "inventory_patrol",  # any registered adapter is fine
            "--baseline-reports", str(p0), str(p1),
            "--output", str(out_path),
            "--log-level", "WARNING",
        ]
    )
    assert rc == 0
    assert out_path.exists()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["skill_name"] == "inventory_patrol"
    assert payload["versions"] == ["v0", "v1"]
    assert payload["totals_per_version"]["v0"]["n_failed"] == 1
    assert payload["totals_per_version"]["v1"]["n_failed"] == 2
    # Two clusters: (recall_miss, threshold) and (accuracy_miss, dup).
    keys = {(c["classification"], c["archetype"]) for c in payload["clusters"]}
    assert ("recall_miss", "threshold") in keys
    assert ("accuracy_miss", "dup") in keys
    # threshold cluster should be cross-version consistent (syn_threshold_01 in both).
    threshold_cluster = next(
        c for c in payload["clusters"]
        if c["classification"] == "recall_miss" and c["archetype"] == "threshold"
    )
    assert threshold_cluster["cross_version_consistent"] is True
