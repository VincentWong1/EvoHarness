"""Tests for `scripts/render_verification_report.py`."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "render_verification_report.py"
TEMPLATE_PATH = REPO_ROOT / "templates" / "verification_report.html.j2"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "render_verification_report", SCRIPT_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["render_verification_report"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def rv_mod():
    return _load_module()


def _make_diff(
    versions: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "config": config or {
            "n_resamples": 1000, "ci": 0.95, "seed": 42,
            "hard_gate_recall": 0.98, "hard_gate_accuracy": 0.98,
        },
        "versions": versions or [],
        "diffs_present": False,
    }


def _make_version(
    *, version: str = "v0", recall: float = 1.0, accuracy: float = 1.0,
    training_score: float = 0.95, steps: float = 2.0, routing_recall: float = 1.0,
    n_total: int = 10, n_scored: int = 10, n_errored: int = 0,
    failure_attribution: dict[str, int] | None = None,
    hard_gate_pass: bool = True,
) -> dict[str, Any]:
    return {
        "version": version,
        "skill_path": "",
        "model": "",
        "n_total": n_total,
        "n_scored": n_scored,
        "n_errored": n_errored,
        "metrics": {
            "recall": {"point": recall, "ci_lo": recall, "ci_hi": recall},
            "accuracy": {"point": accuracy, "ci_lo": accuracy, "ci_hi": accuracy},
            "training_score": {"point": training_score, "ci_lo": training_score, "ci_hi": training_score},
            "steps": {"point": steps, "ci_lo": steps, "ci_hi": steps},
            "routing_recall": {"point": routing_recall, "ci_lo": routing_recall, "ci_hi": routing_recall},
        },
        "failure_attribution": failure_attribution or {"ok": n_total},
        "hard_gate_pass": hard_gate_pass,
    }


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_module_exposes_expected_symbols(rv_mod) -> None:
    for sym in ("render", "_parse_args", "main", "_fmt_metric", "_bar_class", "_row_class"):
        assert hasattr(rv_mod, sym), f"missing {sym}"


def test_argparse_requires_diff_json_and_output(rv_mod) -> None:
    with pytest.raises(SystemExit):
        rv_mod._parse_args([])
    with pytest.raises(SystemExit):
        rv_mod._parse_args(["--diff-json", "x.json"])


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def test_fmt_metric_handles_missing(rv_mod) -> None:
    v = _make_version()
    assert rv_mod._fmt_metric(v, "nonexistent") == "·"
    # steps should format as count (1 decimal), not 3
    s = rv_mod._fmt_metric(v, "steps")
    assert "2.0" in s


def test_fmt_metric_includes_ci_bracket(rv_mod) -> None:
    v = _make_version()
    s = rv_mod._fmt_metric(v, "recall")
    assert "1.000" in s
    assert "[1.000, 1.000]" in s


def test_bar_class_thresholds(rv_mod) -> None:
    assert rv_mod._bar_class("recall", 0.99) == "good"
    assert rv_mod._bar_class("recall", 0.85) == ""
    assert rv_mod._bar_class("recall", 0.5) == "warn"
    assert rv_mod._bar_class("training_score", 0.96) == "good"
    assert rv_mod._bar_class("training_score", 0.7) == "warn"


def test_row_class_marks_failing_gate(rv_mod) -> None:
    assert rv_mod._row_class(_make_version(hard_gate_pass=True)) == ""
    assert rv_mod._row_class(_make_version(hard_gate_pass=False)) == "highlight-regress"


# ---------------------------------------------------------------------------
# render() output
# ---------------------------------------------------------------------------


def test_render_minimal_diff(rv_mod) -> None:
    diff = _make_diff(versions=[_make_version()])
    html = rv_mod.render(diff=diff, template_path=TEMPLATE_PATH, skill_name="myskill")
    assert "<!DOCTYPE html>" in html
    assert "myskill" in html
    # Headline table contains the version label.
    assert "v0" in html
    # Hard-gate verdict callout shows pass.
    assert "PASS" in html


def test_render_marks_failing_versions(rv_mod) -> None:
    diff = _make_diff(versions=[
        _make_version(version="v0", hard_gate_pass=True),
        _make_version(version="v1", recall=0.5, hard_gate_pass=False,
                      failure_attribution={"ok": 5, "recall_miss": 5}),
    ])
    html = rv_mod.render(diff=diff, template_path=TEMPLATE_PATH, skill_name="x")
    # Failing-version pill in headline table.
    assert "FAIL" in html
    # Hard gate verdict callout calls out the failing version.
    assert "fail the hard gate" in html
    # Failure attribution table includes recall_miss.
    assert "recall_miss" in html


def test_render_no_failure_shows_ceiling_callout(rv_mod) -> None:
    diff = _make_diff(versions=[_make_version()])
    html = rv_mod.render(diff=diff, template_path=TEMPLATE_PATH, skill_name="x")
    assert "Synthetic ceiling reached" in html


def test_render_includes_narrative_when_provided(rv_mod, tmp_path) -> None:
    diff = _make_diff(versions=[_make_version()])
    narrative_text = "## Lessons\n- We found X.\n- Future work: Y.\n"
    html = rv_mod.render(
        diff=diff,
        narrative=(narrative_text, "/tmp/narrative.md"),
        template_path=TEMPLATE_PATH,
        skill_name="x",
    )
    assert "Narrative" in html
    # narrative content escaped into <pre>; check exact text appears.
    assert "We found X" in html
    assert "Future work: Y" in html


def test_render_includes_cluster_table_when_provided(rv_mod) -> None:
    diff = _make_diff(versions=[_make_version()])
    cluster_taxonomy = {
        "skill_name": "myskill",
        "versions": ["v0"],
        "totals_per_version": {"v0": {"n": 10, "n_failed": 1}},
        "clusters": [
            {
                "classification": "recall_miss",
                "archetype": "threshold",
                "case_ids": ["syn_threshold_01"],
                "by_version": {"v0": ["syn_threshold_01"]},
                "frequency": 1,
                "cross_version_consistent": True,
                "n_versions_present": 1,
            }
        ],
    }
    html = rv_mod.render(
        diff=diff,
        cluster=(cluster_taxonomy, "/tmp/taxonomy.json"),
        template_path=TEMPLATE_PATH,
    )
    # Skill name was derived from cluster.
    assert "myskill" in html
    assert "Cross-version failure clusters" in html
    assert "syn_threshold_01" in html
    assert "threshold" in html


def test_render_omits_cluster_section_when_absent(rv_mod) -> None:
    diff = _make_diff(versions=[_make_version()])
    html = rv_mod.render(diff=diff, template_path=TEMPLATE_PATH, skill_name="x")
    assert "Cross-version failure clusters" not in html


def test_render_omits_narrative_section_when_absent(rv_mod) -> None:
    diff = _make_diff(versions=[_make_version()])
    html = rv_mod.render(diff=diff, template_path=TEMPLATE_PATH, skill_name="x")
    assert "Narrative" not in html


def test_render_html_escapes_user_input(rv_mod) -> None:
    """Skill name & narrative go through autoescape — no XSS-style injection."""
    diff = _make_diff(versions=[_make_version()])
    html = rv_mod.render(
        diff=diff,
        narrative=("<script>alert(1)</script>", "/tmp/n.md"),
        template_path=TEMPLATE_PATH,
        skill_name="<b>bad</b>",
    )
    # Original raw tag should not appear; escaped form should.
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
    assert "<b>bad</b>" not in html
    assert "&lt;b&gt;bad&lt;/b&gt;" in html


def test_render_handles_empty_versions_gracefully(rv_mod) -> None:
    """Edge: a diff with zero versions should not crash."""
    diff = _make_diff(versions=[])
    html = rv_mod.render(diff=diff, template_path=TEMPLATE_PATH, skill_name="x")
    assert "<!DOCTYPE html>" in html


# ---------------------------------------------------------------------------
# CLI end-to-end
# ---------------------------------------------------------------------------


def test_cli_writes_html_file(rv_mod, tmp_path) -> None:
    diff = _make_diff(versions=[
        _make_version(version="v0"),
        _make_version(version="v1", recall=0.97, accuracy=0.97,
                      hard_gate_pass=False,
                      failure_attribution={"ok": 9, "accuracy_miss": 1}),
    ])
    diff_path = tmp_path / "diff.json"
    diff_path.write_text(json.dumps(diff), encoding="utf-8")
    out_path = tmp_path / "report.html"
    rc = rv_mod.main([
        "--diff-json", str(diff_path),
        "--output", str(out_path),
        "--skill-name", "smoke_skill",
        "--log-level", "WARNING",
    ])
    assert rc == 0
    assert out_path.exists()
    content = out_path.read_text(encoding="utf-8")
    assert "smoke_skill" in content
    assert "<!DOCTYPE html>" in content
    assert "v0" in content and "v1" in content
    assert "FAIL" in content
    assert "accuracy_miss" in content


def test_cli_with_real_inventory_patrol_diff(rv_mod, tmp_path) -> None:
    """Smoke: render against an existing real diff_summary.json from artifacts/.

    This locks in compatibility with the actual schema diff_skill.py emits.
    """
    real_diff_path = (
        REPO_ROOT
        / "artifacts" / "skills" / "inventory_patrol" / "by_model"
        / "glm-5.1-v3" / "syn55" / "diff" / "diff_summary.json"
    )
    if not real_diff_path.exists():
        pytest.skip(f"real diff not found at {real_diff_path}")
    out_path = tmp_path / "real_report.html"
    rc = rv_mod.main([
        "--diff-json", str(real_diff_path),
        "--output", str(out_path),
        "--skill-name", "inventory_patrol",
        "--log-level", "WARNING",
    ])
    assert rc == 0
    content = out_path.read_text(encoding="utf-8")
    # Should contain v0.5 and v3 from the real artifact.
    assert "v0.5" in content
    assert "v3" in content
    # Should be a substantive document (>3KB).
    assert len(content) > 3000
