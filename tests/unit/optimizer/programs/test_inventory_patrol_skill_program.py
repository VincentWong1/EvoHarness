"""Tests for the SKILL.md-as-Program wrapper (Phase E1).

Covers:
- Signature structural contract (input/output names + types)
- v0.5 body injection at import time
- `_split_instruction_to_description_and_body` edge cases
- `set_instructions()` keeps `current_description` in sync
- `_strip_frontmatter` behavior
- DummyLM end-to-end smoke (Predict round-trip on the live Signature)
"""

from __future__ import annotations

from pathlib import Path

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from self_deep_agents.optimizer.programs.inventory_patrol_skill_program import (
    DESCRIPTION_MAX_CHARS,
    InventoryPatrolSkillProgram,
    InventoryPatrolSkillSignature,
    _split_instruction_to_description_and_body,
    _strip_frontmatter,
    load_v05_skill_body,
)


# ---------- structural contract ----------


def test_signature_has_expected_io_fields() -> None:
    ins = list(InventoryPatrolSkillSignature.input_fields.keys())
    outs = list(InventoryPatrolSkillSignature.output_fields.keys())
    assert set(ins) == {"user_query", "merchant_state"}
    assert set(outs) == {"queried_skus", "queried_inventory", "alerts"}


def test_signature_input_types_match_dataset_keys() -> None:
    """Inputs must match `_INPUT_KEYS` from the dataset wrapper, otherwise
    `dspy.Example.with_inputs(...)` won't bind correctly when MIPROv2 calls
    `program(**example.inputs())`."""
    from self_deep_agents.optimizer.datasets.inventory_patrol import _INPUT_KEYS

    assert set(_INPUT_KEYS) == set(InventoryPatrolSkillSignature.input_fields.keys())


def test_module_wraps_predict_over_signature() -> None:
    program = InventoryPatrolSkillProgram()
    assert isinstance(program.skill, dspy.Predict)
    # Predict's signature should match (instance class equivalence; with_instructions
    # creates a subclass, so use issubclass on the live class).
    assert issubclass(program.skill.signature, InventoryPatrolSkillSignature) or \
           program.skill.signature is InventoryPatrolSkillSignature


# ---------- v0.5 body injection ----------


def test_v05_body_loads_and_is_non_empty() -> None:
    body = load_v05_skill_body()
    assert body
    assert "napos-cli" in body
    assert "REQUIRED" in body
    assert "Step 1" in body or "工作流程" in body


def test_signature_initial_instructions_contain_v05_workflow() -> None:
    """The Signature docstring must be replaced by the v0.5 body so MIPROv2's
    very first candidate equals 'v0.5 baseline'."""
    instructions = InventoryPatrolSkillSignature.instructions or ""
    assert "napos-cli" in instructions
    assert "REQUIRED" in instructions


def test_program_current_description_derived_from_v05_body() -> None:
    """`current_description` is the routing-time projection of the body's
    first line/sentence — must be non-empty after init."""
    program = InventoryPatrolSkillProgram()
    assert program.current_description
    assert len(program.current_description) <= DESCRIPTION_MAX_CHARS


# ---------- _strip_frontmatter ----------


def test_strip_frontmatter_with_yaml_block() -> None:
    text = "---\nname: x\ndesc: y\n---\nbody line 1\nbody line 2\n"
    fm, body = _strip_frontmatter(text)
    assert "name: x" in fm
    assert "desc: y" in fm
    assert body == "body line 1\nbody line 2"  # splitlines() drops trailing \n


def test_strip_frontmatter_no_frontmatter_passes_through() -> None:
    text = "no frontmatter here\nline 2"
    fm, body = _strip_frontmatter(text)
    assert fm == ""
    assert body == text


def test_strip_frontmatter_unterminated_returns_original() -> None:
    text = "---\nname: oops\nno closing"
    fm, body = _strip_frontmatter(text)
    assert fm == ""
    assert body == text


# ---------- _split_instruction_to_description_and_body ----------


def test_split_empty_input() -> None:
    desc, body = _split_instruction_to_description_and_body("")
    assert desc == ""
    assert body == ""


def test_split_single_short_line() -> None:
    desc, body = _split_instruction_to_description_and_body("巡检必选品库存")
    assert desc == "巡检必选品库存"
    assert body == "巡检必选品库存"


def test_split_multi_paragraph_uses_first_line_as_description() -> None:
    text = "通过 napos-cli 巡检必选品库存\n## 工作流程\nStep 1 ..."
    desc, body = _split_instruction_to_description_and_body(text)
    assert desc == "通过 napos-cli 巡检必选品库存"
    assert body == text  # body is the FULL instruction, not stripped


def test_split_uses_chinese_period_as_sentence_terminator() -> None:
    text = "通过 napos-cli 巡检必选品库存。详细步骤如下。Step 1: ..."
    desc, body = _split_instruction_to_description_and_body(text)
    assert desc == "通过 napos-cli 巡检必选品库存"
    assert body == text


def test_split_caps_description_at_max_chars() -> None:
    long_line = "a" * 200
    desc, body = _split_instruction_to_description_and_body(long_line)
    assert len(desc) == DESCRIPTION_MAX_CHARS
    assert body == long_line


def test_split_handles_english_punctuation() -> None:
    text = "Inventory patrol for required SKUs. Then alert."
    desc, body = _split_instruction_to_description_and_body(text)
    assert desc == "Inventory patrol for required SKUs"
    assert body == text


def test_split_strips_surrounding_whitespace() -> None:
    text = "  \n  hello world  \n  more"
    desc, body = _split_instruction_to_description_and_body(text)
    assert desc == "hello world"
    assert body.startswith("hello world")  # leading whitespace stripped


def test_split_skips_h1_markdown_header() -> None:
    """Real MIPROv2-proposed instructions almost always start with a section
    header like `# 必选品库存巡检`. A bare header is useless to the SkillRouter
    (the candidate name already carries that info), so the splitter must walk
    past it to the first prose line."""
    text = "# 必选品库存巡检\n通过 napos-cli 巡检必选品库存。详细步骤如下"
    desc, body = _split_instruction_to_description_and_body(text)
    assert desc == "通过 napos-cli 巡检必选品库存"
    # body keeps the full text including header — body is for harness system prompt
    assert body == text


def test_split_skips_multiple_consecutive_headers() -> None:
    """Some proposals stack `# title` + `## subtitle` before any prose. Skip
    all of them."""
    text = "# 必选品库存巡检\n## 工作流程\n### Step 1\n通过 CLI 命令获取分组信息"
    desc, _ = _split_instruction_to_description_and_body(text)
    assert desc == "通过 CLI 命令获取分组信息"


def test_split_falls_back_to_header_when_no_prose() -> None:
    """Defensive: a degenerate all-headers instruction should still produce
    SOMETHING non-empty (the first header), not an empty description that
    would make the SkillRouter blind."""
    text = "# 必选品库存巡检\n## 工作流程"
    desc, _ = _split_instruction_to_description_and_body(text)
    assert desc == "# 必选品库存巡检"


def test_split_does_not_skip_inline_hash() -> None:
    """`#tag` (no space after #) is NOT a markdown header — it's body text.
    Only ATX headers (`#` followed by space) should be skipped."""
    text = "#hashtag-not-a-header is fine\nmore"
    desc, _ = _split_instruction_to_description_and_body(text)
    assert desc == "#hashtag-not-a-header is fine"


# ---------- set_instructions ----------


def test_set_instructions_updates_signature_and_description() -> None:
    program = InventoryPatrolSkillProgram()
    new_text = "New routing description。Detailed body line 2.\nLine 3"
    program.set_instructions(new_text)
    assert program.skill.signature.instructions == new_text  # body == full text
    assert program.current_description == "New routing description"


def test_set_instructions_handles_empty_string() -> None:
    """Empty input → body is delegated to dspy's `with_instructions("")`
    (which falls back to its auto-generated default). v0.5 body must be gone.
    `current_description` is now a derived view of whatever signature.instructions
    ends up as — we don't promise a specific value here, only that v0.5 is purged."""
    program = InventoryPatrolSkillProgram()
    program.set_instructions("")
    assert "napos-cli" not in (program.skill.signature.instructions or "")


def test_set_instructions_does_not_mutate_other_program_instances() -> None:
    """`with_instructions` returns a new Signature subclass — applying it
    to one program must not leak into a freshly constructed sibling."""
    p1 = InventoryPatrolSkillProgram()
    p1.set_instructions("entirely different prompt 1")
    p2 = InventoryPatrolSkillProgram()
    assert "entirely different prompt 1" not in (p2.skill.signature.instructions or "")


def test_current_description_reflects_direct_signature_mutation() -> None:
    """MIPROv2 mutates `predictor.signature` in-place via `set_signature`
    (see dspy/teleprompt/utils.py) — it does NOT call our `set_instructions`.
    `current_description` must therefore be a derived view, not a cached
    sidecar field, otherwise every MIPROv2 candidate would route with v0.5's
    description and the routing-gated metric would be vacuous."""
    program = InventoryPatrolSkillProgram()
    new_sig = program.skill.signature.with_instructions(
        "通过 CLI 巡检必选品。详细步骤..."
    )
    # Simulate what `dspy.teleprompt.utils.set_signature(predictor, new_sig)` does.
    program.skill.signature = new_sig
    assert program.current_description == "通过 CLI 巡检必选品"


def test_current_description_is_a_property_not_an_instance_attribute() -> None:
    """Lock the contract: `current_description` must NOT live in __dict__,
    so deepcopy can't snapshot a stale value."""
    program = InventoryPatrolSkillProgram()
    assert "current_description" not in program.__dict__
    assert isinstance(
        type(program).__dict__.get("current_description"), property
    ), "current_description must be a class-level @property"


# ---------- DummyLM end-to-end smoke ----------


def test_program_dummy_lm_round_trip() -> None:
    """Verify the Signature's IO contract round-trips through dspy.Predict +
    DummyLM. If this passes, MIPROv2's per-candidate eval calls (which do
    exactly `program(**example.inputs())`) will work on the same shape."""
    scripted = [
        {
            "queried_skus": '["sku_a", "sku_b"]',
            "queried_inventory": '{"sku_a": 10, "sku_b": null}',
            "alerts": '[{"skuName": "sku_a", "stock": 10, "maxStock": 200}]',
        }
    ]
    program = InventoryPatrolSkillProgram()
    with dspy.context(lm=DummyLM(answers=scripted)):
        pred = program(
            user_query="盘点必选品库存",
            merchant_state={"shop_id": "S1"},
        )
    # DummyLM emits the raw strings; dspy adapter parses them per field type.
    assert pred.queried_skus == ["sku_a", "sku_b"]
    assert pred.queried_inventory == {"sku_a": 10, "sku_b": None}
    assert pred.alerts == [{"skuName": "sku_a", "stock": 10, "maxStock": 200}]
