"""Skill-agnostic DSPy program factory for SKILL.md-level MIPROv2 optimization.

Optimization surface for MIPROv2 (same shape as inventory_patrol_skill_program):
    program.skill.signature.instructions  ← MIPROv2 rewrites this
    program.skill.demos                   ← MIPROv2 bootstraps these

The Signature class itself (input/output field schema) is per-skill —
`adapter.dspy_signature()` returns a `type[dspy.Signature]`. This module wraps
it in a `dspy.Predict` + derived `current_description` property so the routing
layer can see MIPROv2's in-place signature mutations without sync ceremony.

Markdown helpers (`_strip_frontmatter`, `_first_prose_line`,
`_split_instruction_to_description_and_body`) are copied over verbatim —
they're skill-agnostic string surgery on candidate SKILL.md bodies.
"""

from __future__ import annotations

import re

import dspy

from self_deep_agents.optimizer.adapter import SkillAdapter


DESCRIPTION_MAX_CHARS = 80

_SENTENCE_END_RE = re.compile(r"[。.!?！？]")
_MD_HEADER_RE = re.compile(r"^#{1,6}\s")


def _strip_frontmatter(text: str) -> tuple[str, str]:
    """Split a markdown file with `---` frontmatter into (frontmatter, body).

    Returns ("", text) if no frontmatter. Frontmatter excludes the fences.
    """
    if not text.startswith("---"):
        return "", text.lstrip("\n")
    lines = text.splitlines()
    if len(lines) < 2:
        return "", text
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return "", text
    fm = "\n".join(lines[1:end])
    body = "\n".join(lines[end + 1 :]).lstrip("\n")
    return fm, body


def _first_prose_line(text: str) -> str:
    """First non-empty, non-header line; falls back to first non-empty line."""
    fallback = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if not fallback:
            fallback = line
        if _MD_HEADER_RE.match(line):
            continue
        return line
    return fallback


def _split_instruction_to_description_and_body(
    instruction: str,
    *,
    max_chars: int = DESCRIPTION_MAX_CHARS,
) -> tuple[str, str]:
    """Split a MIPROv2-proposed instruction string into (description, body).

    Policy:
    - description = first prose line (skipping markdown headers), OR the
      substring up to the first sentence terminator (。.?!！？), whichever
      yields a shorter non-empty result. Capped at `max_chars`.
    - body = the FULL original instruction — description is a routing-only
      projection, not a removed prefix. MIPROv2's instruction remains the
      single source of truth for the harness system prompt.
    """
    text = (instruction or "").strip()
    if not text:
        return "", ""

    first_line = _first_prose_line(text)
    m = _SENTENCE_END_RE.search(first_line)
    first_sentence = first_line[: m.start()].strip() if m else first_line

    candidate = min(
        (s for s in (first_line, first_sentence) if s),
        key=len,
        default=first_line,
    )
    description = candidate[:max_chars].strip()
    return description, text


class SkillProgram(dspy.Module):
    """Generic SKILL.md-as-Program: a thin dspy.Predict over an adapter-provided Signature.

    Why not reuse InventoryPatrolSkillProgram: the Signature's input/output
    fields differ per skill (that's the whole point of the adapter pivot).
    Framework builds a fresh SkillProgram per skill, seeded from adapter +
    initial SKILL.md body.

    `current_description` is a derived property (not a cached field) because
    MIPROv2 mutates `self.skill.signature` in-place; a cached value would
    leave routing stuck on the initial description.

    forward() dispatches on the Signature's declared InputField names via
    `**kwargs` — adapter owns which inputs exist, program just forwards.
    """

    def __init__(self, signature_cls: type[dspy.Signature]) -> None:
        super().__init__()
        self.skill = dspy.Predict(signature_cls)

    @property
    def current_description(self) -> str:
        description, _ = _split_instruction_to_description_and_body(
            self.skill.signature.instructions or ""
        )
        return description

    def set_instructions(self, instructions: str) -> None:
        """Apply a new instruction string (e.g. a hand-built candidate).

        MIPROv2 does NOT call this — it assigns to `self.skill.signature`
        directly. Kept for ad-hoc / testing use.
        """
        _, body = _split_instruction_to_description_and_body(instructions)
        self.skill.signature = self.skill.signature.with_instructions(body)

    def forward(self, **kwargs) -> dspy.Prediction:
        return self.skill(**kwargs)


def make_dspy_program(
    adapter: SkillAdapter, skill_md_text: str | None = None
) -> SkillProgram:
    """Build a SkillProgram seeded from `skill_md_text` (frontmatter stripped).

    If `skill_md_text` is None or empty, the Signature's default docstring is
    kept (useful for tests that don't need the real body; MIPROv2 will
    overwrite on first candidate anyway).
    """
    program = SkillProgram(adapter.dspy_signature())
    if skill_md_text:
        _, body = _strip_frontmatter(skill_md_text)
        body = body.strip()
        if body:
            program.skill.signature = program.skill.signature.with_instructions(body)
    return program


__all__ = [
    "DESCRIPTION_MAX_CHARS",
    "SkillProgram",
    "make_dspy_program",
    "_strip_frontmatter",
    "_first_prose_line",
    "_split_instruction_to_description_and_body",
]
