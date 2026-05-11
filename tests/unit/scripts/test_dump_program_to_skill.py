"""Tests for `scripts/dump_program_to_skill.py`.

Covers the pure renderer (`render_optimized_skill_md`) end-to-end against
realistic compiled-program shapes, plus the `dump()` IO wrapper. The
renderer is what must stay correct across MIPROv2 versions; the IO wrapper
is just disk plumbing.

Architectural invariant we lock down here:
- Only `description` may be rewritten in the frontmatter; `name` and any
  other v0.5 keys must round-trip byte-equivalent so the openclaw skill
  contract isn't accidentally violated.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "dump_program_to_skill.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("dump_program_to_skill", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["dump_program_to_skill"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dump_mod():
    return _load_module()


# A realistic v0.5-shaped SKILL.md (frontmatter has `name` plus an extra key
# we want to confirm is preserved verbatim).
_V05_TEXT = """---
name: inventory_patrol
description: 旧版的描述，必须被覆盖
allowed-tools: ['bash']
---

# 必选品库存巡检
old body line 1
old body line 2
"""

# Mimics what `dspy.Module.save(json_path)` writes for our program.
_COMPILED_BASIC = {
    "skill": {
        "signature": {
            "instructions": (
                "通过 napos-cli 巡检必选品库存。详细步骤：先列出 groups，"
                "再 group list 拿 stock，对低库存 SKU 发告警。"
            ),
            "fields": [],
        },
        "demos": [],
    }
}


# ---------------------------------------------------------------------------
# render_optimized_skill_md — pure function
# ---------------------------------------------------------------------------


def test_render_overwrites_description_only(dump_mod) -> None:
    out = dump_mod.render_optimized_skill_md(compiled=_COMPILED_BASIC, v05_text=_V05_TEXT)
    fm, _ = dump_mod._split_v05_frontmatter(out)

    # Description rewritten to the splitter's projection of the new instruction.
    assert fm["description"].startswith("通过 napos-cli 巡检必选品库存")
    assert fm["description"] != "旧版的描述，必须被覆盖"
    # name + allowed-tools preserved byte-equivalent.
    assert fm["name"] == "inventory_patrol"
    assert fm["allowed-tools"] == ["bash"]


def test_render_uses_full_instructions_as_body(dump_mod) -> None:
    """Body is the FULL instruction text — description is just a projection,
    not a removed prefix. Matches `_split_instruction_to_description_and_body`
    semantics."""
    out = dump_mod.render_optimized_skill_md(compiled=_COMPILED_BASIC, v05_text=_V05_TEXT)
    # Original instruction text appears verbatim in the body.
    assert "对低库存 SKU 发告警" in out
    # And so does the description-projection (since body=full instruction).
    assert "通过 napos-cli 巡检必选品库存" in out
    # Old v0.5 body text must NOT survive — body comes entirely from the
    # compiled program, not from v0.5.
    assert "old body line 1" not in out


def test_render_strips_demos_by_default(dump_mod) -> None:
    """Default mode: demos are stripped from SKILL.md so they don't inflate
    the system prompt. They live in the examples sidecar instead.

    Why: harness streams the entire SKILL.md as system prompt
    (`pm.set_inline("system", skill_md_text)` in the runner), so demos in
    SKILL.md become implicit few-shots — confounding the optimizer's body
    contribution and burning prefill tokens.
    """
    compiled = {
        "skill": {
            "signature": {"instructions": "do stuff. step 1: x"},
            "demos": [
                {"user_query": "巡检", "queried_skus": ["A"]},
                {"user_query": "其他", "queried_skus": ["B", "C"]},
            ],
        }
    }
    out = dump_mod.render_optimized_skill_md(compiled=compiled, v05_text=_V05_TEXT)
    assert "## Demos" not in out
    assert "### Demo 1" not in out
    # Body still rendered.
    assert "do stuff" in out


def test_render_includes_demos_when_flag_set(dump_mod) -> None:
    """Legacy in-band rendering for A/B against the v1-with-demos baseline."""
    compiled = {
        "skill": {
            "signature": {"instructions": "do stuff. step 1: x"},
            "demos": [
                {"user_query": "巡检", "queried_skus": ["A"]},
                {"user_query": "其他", "queried_skus": ["B", "C"]},
            ],
        }
    }
    out = dump_mod.render_optimized_skill_md(
        compiled=compiled, v05_text=_V05_TEXT, include_demos=True
    )
    assert "## Demos" in out
    assert "### Demo 1" in out
    assert "### Demo 2" in out
    assert "```json" in out
    assert "巡检" in out
    assert '"queried_skus"' in out


def test_render_skips_demos_section_when_empty(dump_mod) -> None:
    out = dump_mod.render_optimized_skill_md(
        compiled=_COMPILED_BASIC, v05_text=_V05_TEXT, include_demos=True
    )
    assert "## Demos" not in out


def test_render_examples_sidecar_renders_standalone_file(dump_mod) -> None:
    """Sidecar must be self-contained: a top-level heading + audit comment so
    a reader who finds it without context understands what it is."""
    compiled = {
        "skill": {
            "signature": {"instructions": "do stuff"},
            "demos": [{"user_query": "巡检", "queried_skus": ["A"]}],
        }
    }
    out = dump_mod.render_examples_sidecar(compiled)
    assert out.startswith("# inventory_patrol")
    assert "MIPROv2 bootstrap" in out
    assert "### Demo 1" in out
    assert "巡检" in out


def test_render_examples_sidecar_returns_empty_when_no_demos(dump_mod) -> None:
    """Caller is expected to skip writing when sidecar is empty — guards
    against littering the artifact dir with empty files."""
    assert dump_mod.render_examples_sidecar(_COMPILED_BASIC) == ""


def test_render_rejects_empty_instructions(dump_mod) -> None:
    """Empty body would silently produce a SKILL.md the harness can't use.
    Refuse loudly so a broken MIPROv2 run doesn't ship a no-op skill."""
    compiled = {"skill": {"signature": {"instructions": "   \n  "}, "demos": []}}
    with pytest.raises(ValueError, match="empty instructions"):
        dump_mod.render_optimized_skill_md(compiled=compiled, v05_text=_V05_TEXT)


def test_render_tolerates_unwrapped_compiled_shape(dump_mod) -> None:
    """Older dspy versions / hand-edited artifacts may not nest under `skill`.
    Falling back to the top-level dict keeps the dumper resilient."""
    compiled = {
        "signature": {"instructions": "flat body"},
        "demos": [],
    }
    out = dump_mod.render_optimized_skill_md(compiled=compiled, v05_text=_V05_TEXT)
    assert "flat body" in out


def test_render_starts_and_ends_with_frontmatter_delimiters(dump_mod) -> None:
    """SKILL.md downstream parsers (openclaw + our SkillRouter) require the
    classic `---` frontmatter envelope — assert the rendered output is
    well-formed."""
    out = dump_mod.render_optimized_skill_md(compiled=_COMPILED_BASIC, v05_text=_V05_TEXT)
    lines = out.splitlines()
    assert lines[0].strip() == "---"
    # There must be a closing --- before any body content.
    closing = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            closing = i
            break
    assert closing is not None
    # And the YAML between them parses cleanly.
    fm_text = "\n".join(lines[1:closing])
    fm = yaml.safe_load(fm_text)
    assert isinstance(fm, dict)
    assert fm["name"] == "inventory_patrol"


def test_render_output_is_re_parseable_by_skill_router(dump_mod) -> None:
    """End-to-end loop: render → parse_frontmatter → expect description and
    name back. Catches any escaping bug that would break router discovery."""
    from self_deep_agents.harness.router.skill_router import parse_frontmatter

    out = dump_mod.render_optimized_skill_md(compiled=_COMPILED_BASIC, v05_text=_V05_TEXT)
    fm = parse_frontmatter(out)
    assert fm is not None
    assert fm["name"] == "inventory_patrol"
    assert fm["description"]
    assert fm["description"] != "旧版的描述，必须被覆盖"


# ---------------------------------------------------------------------------
# _split_v05_frontmatter — input validation
# ---------------------------------------------------------------------------


def test_split_v05_rejects_missing_frontmatter(dump_mod) -> None:
    with pytest.raises(ValueError, match="opening"):
        dump_mod._split_v05_frontmatter("# no frontmatter here\nbody")


def test_split_v05_rejects_unclosed_frontmatter(dump_mod) -> None:
    with pytest.raises(ValueError, match="closing"):
        dump_mod._split_v05_frontmatter("---\nname: x\nbody-with-no-closing-delim\n")


# ---------------------------------------------------------------------------
# dump() — IO wrapper
# ---------------------------------------------------------------------------


def test_dump_writes_file_and_returns_path(dump_mod, tmp_path) -> None:
    program_json = tmp_path / "compiled.json"
    program_json.write_text(json.dumps(_COMPILED_BASIC), encoding="utf-8")
    v05 = tmp_path / "v05.md"
    v05.write_text(_V05_TEXT, encoding="utf-8")
    output = tmp_path / "nested" / "out" / "optimized_skill.md"

    returned = dump_mod.dump(program_json=program_json, output=output, skill_v05_path=v05)
    assert returned == output
    assert output.is_file()
    text = output.read_text(encoding="utf-8")
    assert "name: inventory_patrol" in text
    assert "通过 napos-cli 巡检必选品库存" in text


def test_dump_writes_examples_sidecar_when_demos_present(dump_mod, tmp_path) -> None:
    """End-to-end: dump() with examples_out + non-empty demos writes BOTH
    files and SKILL.md is demo-free."""
    compiled_with_demos = {
        "skill": {
            "signature": {"instructions": "通过 napos-cli 巡检必选品库存。step 1"},
            "demos": [{"user_query": "巡检", "queried_skus": ["A"]}],
        }
    }
    program_json = tmp_path / "compiled.json"
    program_json.write_text(json.dumps(compiled_with_demos), encoding="utf-8")
    v05 = tmp_path / "v05.md"
    v05.write_text(_V05_TEXT, encoding="utf-8")
    output = tmp_path / "out" / "optimized_skill.md"
    examples_out = tmp_path / "out" / "examples" / "sample.md"

    dump_mod.dump(
        program_json=program_json,
        output=output,
        skill_v05_path=v05,
        examples_out=examples_out,
    )
    assert output.is_file()
    skill_text = output.read_text(encoding="utf-8")
    # Default mode: SKILL.md is clean.
    assert "## Demos" not in skill_text
    # Sidecar present and self-describing.
    assert examples_out.is_file()
    sidecar_text = examples_out.read_text(encoding="utf-8")
    assert sidecar_text.startswith("# inventory_patrol")
    assert "巡检" in sidecar_text


def test_dump_skips_examples_sidecar_when_no_demos(dump_mod, tmp_path) -> None:
    """No demos → no empty sidecar file (avoid artifact dir pollution)."""
    program_json = tmp_path / "compiled.json"
    program_json.write_text(json.dumps(_COMPILED_BASIC), encoding="utf-8")
    v05 = tmp_path / "v05.md"
    v05.write_text(_V05_TEXT, encoding="utf-8")
    output = tmp_path / "out" / "optimized_skill.md"
    examples_out = tmp_path / "out" / "examples" / "sample.md"

    dump_mod.dump(
        program_json=program_json,
        output=output,
        skill_v05_path=v05,
        examples_out=examples_out,
    )
    assert output.is_file()
    assert not examples_out.exists()


def test_dump_include_demos_appends_to_skill_md(dump_mod, tmp_path) -> None:
    """include_demos=True → SKILL.md contains `## Demos` (legacy A/B mode)."""
    compiled_with_demos = {
        "skill": {
            "signature": {"instructions": "通过 napos-cli 巡检必选品库存。step 1"},
            "demos": [{"user_query": "巡检", "queried_skus": ["A"]}],
        }
    }
    program_json = tmp_path / "compiled.json"
    program_json.write_text(json.dumps(compiled_with_demos), encoding="utf-8")
    v05 = tmp_path / "v05.md"
    v05.write_text(_V05_TEXT, encoding="utf-8")
    output = tmp_path / "out" / "optimized_skill.md"

    dump_mod.dump(
        program_json=program_json,
        output=output,
        skill_v05_path=v05,
        include_demos=True,
        examples_out=None,
    )
    skill_text = output.read_text(encoding="utf-8")
    assert "## Demos" in skill_text


def test_dump_examples_out_none_suppresses_sidecar(dump_mod, tmp_path) -> None:
    """examples_out=None disables sidecar regardless of demo count."""
    compiled_with_demos = {
        "skill": {
            "signature": {"instructions": "step 1"},
            "demos": [{"user_query": "巡检", "queried_skus": ["A"]}],
        }
    }
    program_json = tmp_path / "compiled.json"
    program_json.write_text(json.dumps(compiled_with_demos), encoding="utf-8")
    v05 = tmp_path / "v05.md"
    v05.write_text(_V05_TEXT, encoding="utf-8")
    output = tmp_path / "out" / "optimized_skill.md"

    dump_mod.dump(
        program_json=program_json,
        output=output,
        skill_v05_path=v05,
        examples_out=None,
    )
    assert output.is_file()
    # No sidecar anywhere under tmp_path
    assert not (tmp_path / "out" / "examples").exists()


def test_dump_raises_when_program_json_missing(dump_mod, tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        dump_mod.dump(
            program_json=tmp_path / "nope.json",
            output=tmp_path / "out.md",
            skill_v05_path=REPO_ROOT / "data" / "inventory_patrol" / "skill_v0.5.md",
        )


# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------


def test_cli_defaults_point_at_canonical_artifact_dir(dump_mod) -> None:
    args = dump_mod._parse_args([])
    # Must land in the by_model/glm-5.1-mipro/ subdir per E3 plan §F handoff.
    assert "glm-5.1-mipro" in str(args.program_json)
    assert args.output.name == "optimized_skill.md"
    # Sidecar default sits next to the output.
    assert args.examples_out.endswith("examples/sample.md")
    assert "glm-5.1-mipro" in args.examples_out
    # Default mode is demos-stripped (matches user decision: no demos in
    # SKILL.md to keep system prompt clean).
    assert args.include_demos is False


def test_cli_examples_out_empty_string_suppresses_sidecar(dump_mod) -> None:
    args = dump_mod._parse_args(["--examples-out", ""])
    # Empty string is the documented "off switch" — main() converts to None.
    assert args.examples_out == ""


def test_cli_include_demos_flag_parses(dump_mod) -> None:
    args = dump_mod._parse_args(["--include-demos"])
    assert args.include_demos is True
