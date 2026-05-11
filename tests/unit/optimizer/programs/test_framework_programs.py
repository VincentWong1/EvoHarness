"""Smoke tests for optimizer/programs/framework.py."""

from __future__ import annotations

import pytest

from self_deep_agents.optimizer.programs import framework as P


def test_strip_frontmatter_yields_body():
    text = "---\nname: x\ndescription: y\n---\nbody line 1\nbody line 2\n"
    fm, body = P._strip_frontmatter(text)
    assert "name: x" in fm
    assert body.startswith("body line 1")


def test_strip_frontmatter_no_fence_passthrough():
    fm, body = P._strip_frontmatter("just body\n")
    assert fm == ""
    assert body == "just body\n"


def test_split_skips_h1_to_first_prose():
    desc, body = P._split_instruction_to_description_and_body(
        "# 必选品库存巡检\n通过 napos-cli 巡检必选品库存。详细步骤..."
    )
    assert desc == "通过 napos-cli 巡检必选品库存"
    # body is the full original instruction, not the prefix-stripped slice
    assert body.startswith("# 必选品库存巡检")


def test_split_caps_at_max_chars():
    long_line = "a" * 200
    desc, _ = P._split_instruction_to_description_and_body(long_line)
    assert len(desc) <= P.DESCRIPTION_MAX_CHARS


def test_split_empty_input():
    assert P._split_instruction_to_description_and_body("") == ("", "")


def test_make_dspy_program_seeds_instructions(fake_adapter):
    md = "---\nname: x\n---\nfresh body content here\n"
    program = P.make_dspy_program(fake_adapter, md)
    # current_description derives from instructions live
    assert "fresh body" in program.skill.signature.instructions


def test_make_dspy_program_no_text_keeps_default(fake_adapter):
    program = P.make_dspy_program(fake_adapter, None)
    # Signature class default docstring stays in place; just ensure no crash
    assert program.skill.signature is not None


def test_set_instructions_updates_signature(fake_adapter):
    program = P.make_dspy_program(fake_adapter, None)
    program.set_instructions("# header\nnew body line.")
    assert "new body line" in program.skill.signature.instructions
    # description is derived from current signature
    assert program.current_description == "new body line"
