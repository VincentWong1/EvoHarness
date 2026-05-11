"""Tests for `optimizer/skill_package.py` — package-style SKILL.md loader.

Verifies:
- Package detection (directory with SKILL.md vs flat file vs random dir)
- Inlining preserves SKILL.md body order then appends references → examples →
  troubleshooting in deterministic (sorted) order
- Each sub-file gets its `## [relative/path.md]` header so the LLM sees the
  boundary
- `load_skill_text` polymorphism: file passes through, directory routes to
  package loader
- Real v2 package on disk (`data/inventory_patrol/skill_v2/`) loads cleanly
  and contains the expected section markers
"""

from __future__ import annotations

from pathlib import Path

import pytest

from self_deep_agents.optimizer.skill_package import (
    SUBDIR_ORDER,
    is_skill_package,
    load_skill_package,
    load_skill_text,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
V2_PKG = REPO_ROOT / "data" / "inventory_patrol" / "skill_v2"
V05_FLAT = REPO_ROOT / "data" / "inventory_patrol" / "skill_v0.5.md"


# ---------- detection ----------


def test_is_skill_package_true_for_v2(tmp_path: Path) -> None:
    pkg = tmp_path / "x"
    pkg.mkdir()
    (pkg / "SKILL.md").write_text("---\nname: x\n---\nbody\n", encoding="utf-8")
    assert is_skill_package(pkg) is True


def test_is_skill_package_accepts_lowercase_skill_md(tmp_path: Path) -> None:
    pkg = tmp_path / "x"
    pkg.mkdir()
    (pkg / "skill.md").write_text("---\nname: x\n---\nbody\n", encoding="utf-8")
    assert is_skill_package(pkg) is True


def test_is_skill_package_false_for_dir_without_entry(tmp_path: Path) -> None:
    d = tmp_path / "x"
    d.mkdir()
    (d / "README.md").write_text("hi", encoding="utf-8")
    assert is_skill_package(d) is False


def test_is_skill_package_false_for_flat_file() -> None:
    assert is_skill_package(V05_FLAT) is False


# ---------- loader ----------


def test_load_package_starts_with_skill_md_body(tmp_path: Path) -> None:
    pkg = tmp_path / "p"
    pkg.mkdir()
    (pkg / "SKILL.md").write_text("---\nname: p\n---\n# Title\n", encoding="utf-8")
    text = load_skill_package(pkg)
    assert text.startswith("---\nname: p\n---\n# Title")


def test_load_package_inlines_subfiles_with_path_headers(tmp_path: Path) -> None:
    pkg = tmp_path / "p"
    pkg.mkdir()
    (pkg / "SKILL.md").write_text("entry\n", encoding="utf-8")
    (pkg / "references").mkdir()
    (pkg / "references" / "fields.md").write_text("FIELDS\n", encoding="utf-8")
    (pkg / "examples").mkdir()
    (pkg / "examples" / "happy.md").write_text("HAPPY\n", encoding="utf-8")
    (pkg / "troubleshooting").mkdir()
    (pkg / "troubleshooting" / "errs.md").write_text("ERRS\n", encoding="utf-8")
    text = load_skill_package(pkg)
    assert "## [references/fields.md]" in text
    assert "## [examples/happy.md]" in text
    assert "## [troubleshooting/errs.md]" in text
    # Order: entry → references → examples → troubleshooting
    i_entry = text.index("entry")
    i_ref = text.index("FIELDS")
    i_ex = text.index("HAPPY")
    i_ts = text.index("ERRS")
    assert i_entry < i_ref < i_ex < i_ts


def test_load_package_skips_missing_subdirs(tmp_path: Path) -> None:
    pkg = tmp_path / "p"
    pkg.mkdir()
    (pkg / "SKILL.md").write_text("only entry\n", encoding="utf-8")
    text = load_skill_package(pkg)
    # No subdirs → no ## [ ] markers
    for sub in SUBDIR_ORDER:
        assert f"[{sub}/" not in text
    assert "only entry" in text


def test_load_package_subfile_order_is_alphabetical(tmp_path: Path) -> None:
    """Filesystem iteration order is non-deterministic; loader must sort."""
    pkg = tmp_path / "p"
    pkg.mkdir()
    (pkg / "SKILL.md").write_text("entry\n", encoding="utf-8")
    (pkg / "references").mkdir()
    (pkg / "references" / "z.md").write_text("Z\n", encoding="utf-8")
    (pkg / "references" / "a.md").write_text("A\n", encoding="utf-8")
    (pkg / "references" / "m.md").write_text("M\n", encoding="utf-8")
    text = load_skill_package(pkg)
    assert text.index("[references/a.md]") < text.index("[references/m.md]") < text.index("[references/z.md]")


def test_load_package_ignores_non_md_files(tmp_path: Path) -> None:
    pkg = tmp_path / "p"
    pkg.mkdir()
    (pkg / "SKILL.md").write_text("entry\n", encoding="utf-8")
    (pkg / "references").mkdir()
    (pkg / "references" / "data.json").write_text('{"x": 1}', encoding="utf-8")
    (pkg / "references" / "fields.md").write_text("FIELDS\n", encoding="utf-8")
    text = load_skill_package(pkg)
    assert "FIELDS" in text
    assert '{"x": 1}' not in text


def test_load_package_rejects_non_package_dir(tmp_path: Path) -> None:
    d = tmp_path / "x"
    d.mkdir()
    with pytest.raises(ValueError):
        load_skill_package(d)


# ---------- polymorphic load_skill_text ----------


def test_load_skill_text_passes_through_flat_file() -> None:
    text = load_skill_text(V05_FLAT)
    assert text.startswith("---")
    assert "name: inventory_patrol" in text


def test_load_skill_text_routes_to_package_for_dir() -> None:
    text = load_skill_text(V2_PKG)
    # Post-trim (v2.1): only troubleshooting/ sub-dir survives, plus root SKILL.md.
    # The polymorphic loader must still recognize a *dir* (not a flat file) and
    # flatten any sub-files present.
    assert "## [troubleshooting/" in text


# ---------- v2 real package smoke ----------


def test_real_v2_package_loads() -> None:
    """The actual v2 package on disk must load without errors and contain
    every sub-file we ship.

    Trimmed to v2.1 layout (2026-05-10 task #41 follow-up): references/ and
    examples/ removed entirely, only troubleshooting/null-maxstock.md kept as
    inline reference. Other troubleshooting sub-files (cli-errors,
    output-discipline) were collapsed into one inline line in SKILL.md.
    """
    text = load_skill_package(V2_PKG)
    expected_markers = [
        "## [troubleshooting/null-maxstock.md]",
    ]
    for m in expected_markers:
        assert m in text, f"missing section: {m}"
    # Regression guard: deleted sub-files MUST NOT reappear silently.
    forbidden = [
        "## [references/",
        "## [examples/",
        "## [troubleshooting/cli-errors.md]",
        "## [troubleshooting/output-discipline.md]",
    ]
    for f in forbidden:
        assert f not in text, f"unexpected resurrected section: {f}"


def test_real_v2_package_preserves_frontmatter() -> None:
    text = load_skill_package(V2_PKG)
    assert text.startswith("---\nname: inventory_patrol\n")
    # Frontmatter description should still be the v2 description (not an old one)
    assert "并发查询" in text or "REQUIRED" in text
