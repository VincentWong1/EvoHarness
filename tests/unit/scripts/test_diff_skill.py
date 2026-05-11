"""C6 + F1 — bootstrap_ci helper and diff_skill end-to-end smoke."""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "diff_skill.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("diff_skill", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["diff_skill"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def diff_skill_mod():
    return _load_module()


# ---------- C6: bootstrap_ci -------------------------------------------------


def test_bootstrap_ci_empty_returns_none(diff_skill_mod):
    p, lo, hi = diff_skill_mod.bootstrap_ci([])
    assert (p, lo, hi) == (None, None, None)


def test_bootstrap_ci_single_collapses_to_point(diff_skill_mod):
    p, lo, hi = diff_skill_mod.bootstrap_ci([0.7])
    assert p == lo == hi == 0.7


def test_bootstrap_ci_constant_sample_zero_width(diff_skill_mod):
    p, lo, hi = diff_skill_mod.bootstrap_ci([0.5] * 10)
    assert p == 0.5
    assert lo == 0.5
    assert hi == 0.5


def test_bootstrap_ci_brackets_point_estimate(diff_skill_mod):
    values = [0.0, 0.0, 0.5, 1.0, 1.0]
    p, lo, hi = diff_skill_mod.bootstrap_ci(values, n_resamples=500, seed=42)
    assert p == pytest.approx(statistics.fmean(values))
    assert lo <= p <= hi
    assert 0.0 <= lo and hi <= 1.0


def test_bootstrap_ci_seed_is_deterministic(diff_skill_mod):
    # Skewed sample so different bootstrap draws hit different percentile cells
    values = [0.05, 0.1, 0.12, 0.15, 0.2, 0.3, 0.45, 0.6, 0.78, 0.85, 0.9, 0.95]
    a = diff_skill_mod.bootstrap_ci(values, n_resamples=500, seed=7)
    b = diff_skill_mod.bootstrap_ci(values, n_resamples=500, seed=7)
    assert a == b
    c = diff_skill_mod.bootstrap_ci(values, n_resamples=500, seed=8)
    # Different seed → bounds shift (point unchanged)
    assert a[0] == c[0]
    assert (a[1], a[2]) != (c[1], c[2])


def test_bootstrap_ci_custom_statistic_median(diff_skill_mod):
    p, lo, hi = diff_skill_mod.bootstrap_ci(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        statistic=statistics.median,
        n_resamples=500,
        seed=42,
    )
    assert p == 3.0
    assert lo <= p <= hi


# ---------- F1: end-to-end ---------------------------------------------------


def _write_report(path: Path, *, version: str, rows: list[dict]) -> None:
    path.write_text(
        json.dumps(
            {
                "version": version,
                "skill_path": f"/tmp/skill_{version}.md",
                "model": "fake",
                "aggregate": {},  # unused by diff_skill
                "rows": rows,
            }
        )
    )


def _ok_row(case_id: str, *, recall=1.0, accuracy=1.0, steps=2) -> dict:
    return {
        "case_id": case_id,
        "report": {
            "recall": recall,
            "accuracy": accuracy,
            "steps": steps,
            "steps_score": max(0.0, 1.0 - steps / 8),
            "training_score": 0.6 * recall + 0.3 * accuracy + 0.1 * max(0.0, 1.0 - steps / 8),
        },
        "classification": "ok" if recall >= 0.999 and accuracy >= 0.999 else "recall_miss",
    }


def _err_row(case_id: str, classification: str = "runner_exception") -> dict:
    return {
        "case_id": case_id,
        "report": None,
        "classification": classification,
    }


def test_diff_skill_end_to_end(diff_skill_mod, tmp_path):
    v0 = tmp_path / "baseline_v0.json"
    v05 = tmp_path / "baseline_v0.5.json"
    _write_report(
        v0,
        version="v0",
        rows=[
            _ok_row("a"),
            _ok_row("b", recall=0.5, accuracy=0.8, steps=3),
            _err_row("c", classification="cli_timeout_unrecovered"),
        ],
    )
    _write_report(
        v05,
        version="v0.5",
        rows=[
            _ok_row("a"),
            _ok_row("b"),
            _err_row("c", classification="cli_timeout_unrecovered"),
        ],
    )

    skill_a = tmp_path / "skill_v0.md"
    skill_b = tmp_path / "skill_v05.md"
    skill_a.write_text("step 1\nstep 2\nstep 3\n")
    skill_b.write_text("step 1\nstep 2 (fixed)\nstep 3\n")

    artifact_dir = tmp_path / "artifacts"

    rc = diff_skill_mod.main(
        [
            "--report", f"v0={v0}",
            "--report", f"v0.5={v05}",
            "--skill", f"v0={skill_a}",
            "--skill", f"v0.5={skill_b}",
            "--artifact-dir", str(artifact_dir),
            "--n-resamples", "200",
            "--log-level", "ERROR",
        ]
    )
    assert rc == 0

    md = (artifact_dir / "diff_summary.md").read_text()
    j = json.loads((artifact_dir / "diff_summary.json").read_text())

    # v0 has a partial-recall row, v0.5 is fully ok → v0.5 mean recall higher
    v0_recall = next(v for v in j["versions"] if v["version"] == "v0")["metrics"]["recall"]["point"]
    v05_recall = next(v for v in j["versions"] if v["version"] == "v0.5")["metrics"]["recall"]["point"]
    assert v05_recall > v0_recall

    # F2: unified diff body present in md
    assert "step 2 (fixed)" in md
    assert "```diff" in md

    # Failure attribution table includes the cli_timeout row
    assert "cli_timeout_unrecovered" in md

    # Hard gate column present in md
    assert "F3 gate" in md

    # JSON gate verdict consistent with thresholds
    for v in j["versions"]:
        recall = v["metrics"]["recall"]["point"]
        accuracy = v["metrics"]["accuracy"]["point"]
        expected = recall >= 0.98 and accuracy >= 0.98
        assert v["hard_gate_pass"] is expected


def test_diff_skill_default_picks_up_artifact_dir_reports(diff_skill_mod, tmp_path):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    _write_report(artifact_dir / "baseline_via_cli_v0.json", version="v0", rows=[_ok_row("a")])
    _write_report(artifact_dir / "baseline_via_cli_v0.5.json", version="v0.5", rows=[_ok_row("a")])

    rc = diff_skill_mod.main(
        ["--artifact-dir", str(artifact_dir), "--n-resamples", "50", "--log-level", "ERROR"]
    )
    assert rc == 0
    j = json.loads((artifact_dir / "diff_summary.json").read_text())
    assert {v["version"] for v in j["versions"]} == {"v0", "v0.5"}


# ---------- F4: failure attribution by archetype ----------------------------


class _StubAdapter:
    """Minimal adapter that maps case_id prefix to archetype."""

    @property
    def name(self) -> str:
        return "stub"

    def archetype(self, case_id: str) -> str:
        parts = case_id.split("_")
        if len(parts) >= 3:
            return parts[1]
        return "unknown"


def test_summarize_version_without_adapter_leaves_by_arch_empty(diff_skill_mod):
    report = {
        "version": "v0",
        "rows": [
            {"case_id": "syn_alpha_01", "report": None, "classification": "recall_miss"},
        ],
    }
    s = diff_skill_mod.summarize_version(
        report, n_resamples=50, ci=0.95, seed=42, adapter=None
    )
    assert s.failure_attribution_by_archetype == {}


def test_summarize_version_with_adapter_populates_by_arch(diff_skill_mod):
    report = {
        "version": "v0",
        "rows": [
            {"case_id": "syn_alpha_01", "report": None, "classification": "recall_miss"},
            {"case_id": "syn_alpha_02", "report": None, "classification": "recall_miss"},
            {"case_id": "syn_beta_01", "report": None, "classification": "accuracy_miss"},
            # ok rows skipped
            {"case_id": "syn_alpha_99", "report": {"recall": 1.0, "accuracy": 1.0,
             "steps": 2, "steps_score": 0.75, "training_score": 0.975},
             "classification": "ok"},
            # None classification skipped
            {"case_id": "syn_alpha_77", "report": None, "classification": None},
        ],
    }
    s = diff_skill_mod.summarize_version(
        report, n_resamples=50, ci=0.95, seed=42, adapter=_StubAdapter()
    )
    assert s.failure_attribution_by_archetype == {
        ("recall_miss", "alpha"): 2,
        ("accuracy_miss", "beta"): 1,
    }


def test_summarize_version_as_dict_flattens_tuple_keys(diff_skill_mod):
    report = {
        "version": "v0",
        "rows": [
            {"case_id": "syn_alpha_01", "report": None, "classification": "recall_miss"},
        ],
    }
    s = diff_skill_mod.summarize_version(
        report, n_resamples=50, ci=0.95, seed=42, adapter=_StubAdapter()
    )
    d = s.as_dict()
    assert d["failure_attribution_by_archetype"] == {"recall_miss|alpha": 1}


def test_diff_skill_cli_with_skill_name_inventory_patrol(diff_skill_mod, tmp_path):
    """End-to-end: --skill-name inventory_patrol wires adapter + F4 section renders."""
    v0 = tmp_path / "baseline_v0.json"
    # Use SKU-prefixed case_ids so inventory_patrol's archetype() returns real buckets.
    _write_report(
        v0,
        version="v0",
        rows=[
            _ok_row("syn_threshold_01"),
            _err_row("syn_dup_02", classification="recall_miss"),
        ],
    )
    artifact_dir = tmp_path / "artifacts"
    rc = diff_skill_mod.main(
        [
            "--report", f"v0={v0}",
            "--artifact-dir", str(artifact_dir),
            "--skill-name", "inventory_patrol",
            "--n-resamples", "50",
            "--log-level", "ERROR",
        ]
    )
    assert rc == 0
    md = (artifact_dir / "diff_summary.md").read_text()
    j = json.loads((artifact_dir / "diff_summary.json").read_text())
    assert j["skill_name"] == "inventory_patrol"
    # F4 section header present in markdown
    assert "F4 — failure attribution by (classification, archetype)" in md
    # JSON includes flattened by_archetype keys (pipe-delimited)
    v0_entry = next(v for v in j["versions"] if v["version"] == "v0")
    keys = v0_entry["failure_attribution_by_archetype"].keys()
    assert all("|" in k for k in keys)


def test_diff_skill_cli_with_skill_name_none_skips_f4(diff_skill_mod, tmp_path):
    v0 = tmp_path / "baseline_v0.json"
    _write_report(
        v0,
        version="v0",
        rows=[_err_row("syn_alpha_01", classification="recall_miss")],
    )
    artifact_dir = tmp_path / "artifacts"
    rc = diff_skill_mod.main(
        [
            "--report", f"v0={v0}",
            "--artifact-dir", str(artifact_dir),
            "--skill-name", "none",
            "--n-resamples", "50",
            "--log-level", "ERROR",
        ]
    )
    assert rc == 0
    j = json.loads((artifact_dir / "diff_summary.json").read_text())
    assert j["skill_name"] == "none"
    # F4 dict empty (no adapter → no archetype mapping)
    v0_entry = next(v for v in j["versions"] if v["version"] == "v0")
    assert v0_entry["failure_attribution_by_archetype"] == {}


def test_diff_skill_cli_with_unknown_skill_name_skips_f4_gracefully(
    diff_skill_mod, tmp_path, caplog
):
    v0 = tmp_path / "baseline_v0.json"
    _write_report(
        v0,
        version="v0",
        rows=[_err_row("syn_alpha_01", classification="recall_miss")],
    )
    artifact_dir = tmp_path / "artifacts"
    rc = diff_skill_mod.main(
        [
            "--report", f"v0={v0}",
            "--artifact-dir", str(artifact_dir),
            "--skill-name", "no_such_skill_xyz",
            "--n-resamples", "50",
            "--log-level", "WARNING",
        ]
    )
    assert rc == 0
    j = json.loads((artifact_dir / "diff_summary.json").read_text())
    assert j["skill_name"] == "no_such_skill_xyz"
    # No adapter resolved → F4 dict empty, no crash
    v0_entry = next(v for v in j["versions"] if v["version"] == "v0")
    assert v0_entry["failure_attribution_by_archetype"] == {}
