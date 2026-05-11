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
