"""Dump a MIPROv2-compiled InventoryPatrolSkillProgram back into SKILL.md.

The compiled artifact (`optimized_program.json` written by
`scripts/optimize_inventory_patrol.py`) carries:
    - `skill.signature.instructions` — the optimizer's chosen body text
    - `skill.demos`                   — bootstrapped few-shot examples

We rebuild a SKILL.md by:
    1. Copying v0.5's frontmatter wholesale, with `description` rewritten to
       the optimizer's projection (via `_split_instruction_to_description_and_body`).
       Other frontmatter keys (`name`, `allowed-tools`, etc.) stay locked —
       per the approved E3 plan, the optimizer is only allowed to touch
       body + description.
    2. Writing the optimizer's instruction text as the body.
    3. By default, demos are STRIPPED from SKILL.md and routed to a sidecar
       `examples/sample.md` next to the output (see `--examples-out`). The
       harness streams the entire SKILL.md as a system prompt
       (`pm.set_inline("system", skill_md_text)` in
       `inventory_patrol_runner.py`), so anything we leave in SKILL.md
       inflates prompt length and steers the LLM via implicit few-shots.
       Demos are bootstrap intermediates — useful for audit, not for runtime.
       Pass `--include-demos` if you need the legacy behavior of appending a
       `## Demos` section to SKILL.md (e.g. to reproduce the v1-with-demos
       baseline run).

Usage:
    python scripts/dump_program_to_skill.py \\
        --program-json artifacts/skills/inventory_patrol/by_model/glm-5.1-mipro/optimized_program.json \\
        --output artifacts/skills/inventory_patrol/by_model/glm-5.1-mipro/optimized_skill.md
        # → also writes artifacts/.../glm-5.1-mipro/examples/sample.md

Defaults point at the canonical artifact dir.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

from self_deep_agents.optimizer.programs.inventory_patrol_skill_program import (
    SKILL_V05_PATH,
    _split_instruction_to_description_and_body,
)

logger = logging.getLogger(__name__)


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROGRAM_JSON = (
    REPO_ROOT
    / "artifacts"
    / "skills"
    / "inventory_patrol"
    / "by_model"
    / "glm-5.1-mipro"
    / "optimized_program.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "artifacts"
    / "skills"
    / "inventory_patrol"
    / "by_model"
    / "glm-5.1-mipro"
    / "optimized_skill.md"
)
# Sidecar default: examples/sample.md next to the dumped SKILL.md. Set to None
# (via `--examples-out ""`) to suppress writing demos anywhere on disk.
DEFAULT_EXAMPLES_OUT = DEFAULT_OUTPUT.parent / "examples" / "sample.md"

# Frontmatter keys the optimizer is allowed to rewrite. Any others are copied
# byte-for-byte from v0.5. Keeping this explicit guards against an
# accidental future change letting MIPROv2 mutate, e.g., `allowed-tools`.
_REWRITABLE_FRONTMATTER_KEYS = frozenset({"description"})


_FRONTMATTER_DELIM = "---"


def _split_v05_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Return (frontmatter_dict, body_str) from a SKILL.md.

    Raises ValueError if v0.5 is missing frontmatter — that would mean the
    repo's source-of-truth file is malformed; better to fail loudly than to
    silently emit a SKILL.md without `name`.
    """
    lines = text.splitlines(keepends=False)
    if not lines or lines[0].strip() != _FRONTMATTER_DELIM:
        raise ValueError("v0.5 SKILL.md has no opening --- frontmatter delimiter")
    end = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == _FRONTMATTER_DELIM:
            end = i
            break
    if end is None:
        raise ValueError("v0.5 SKILL.md frontmatter has no closing --- delimiter")
    fm_text = "\n".join(lines[1:end])
    body = "\n".join(lines[end + 1 :]).lstrip("\n")
    fm = yaml.safe_load(fm_text) or {}
    if not isinstance(fm, dict):
        raise ValueError(f"v0.5 frontmatter parsed to {type(fm).__name__}, want dict")
    return fm, body


def _load_compiled(program_json: Path) -> dict[str, Any]:
    if not program_json.is_file():
        raise FileNotFoundError(f"compiled program JSON missing: {program_json}")
    return json.loads(program_json.read_text(encoding="utf-8"))


def _extract_instructions_and_demos(
    compiled: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Pull the optimizer-chosen instructions + demos from the compiled JSON.

    `dspy.Module.save(json_path)` writes the shape:
        {"<dotted.predictor.path>": {"signature": {"instructions": "..."}, "demos": [...]}}
    For HarnessWrappedProgram the inner predictor lives at `inner.skill`; for a
    bare InventoryPatrolSkillProgram it would be `skill`. We try both, and as
    a last resort accept the legacy un-nested shape (compiled JSON is the
    signature dict directly).
    """
    skill = compiled.get("inner.skill") or compiled.get("skill") or compiled
    sig = skill.get("signature") or {}
    instructions = sig.get("instructions") or ""
    demos = skill.get("demos") or []
    if not isinstance(demos, list):
        demos = []
    return instructions, demos


def _render_demos_block(demos: list[dict[str, Any]], *, standalone: bool = False) -> str:
    """Render bootstrapped few-shot demos as a markdown block.

    Returns "" if no demos. Each demo is a JSON blob in its own fenced block
    so the file is greppable / diff-friendly. Demo dicts can be heterogeneous
    (DSPy serializes Example __dict__); we write them as-is rather than
    projecting to a fixed schema, since this section is informational and a
    future MIPROv2 version might add fields.

    `standalone=True` produces a self-contained file (heading + audit comment
    explain that these are MIPROv2 bootstrap intermediates, not runtime
    config). `standalone=False` produces a `## Demos` section suitable for
    appending to SKILL.md when `--include-demos` is set — note the harness
    DOES stream this into the system prompt, so this mode is for legacy /
    A/B reproduction only.
    """
    if not demos:
        return ""
    parts: list[str] = []
    if standalone:
        parts.append("# inventory_patrol — MIPROv2 bootstrap demos")
        parts.append("")
        parts.append(
            "<!-- 由 MIPROv2 bootstrap 自动选出的 few-shot 示例。"
            "默认不进入 SKILL.md，因此不会出现在运行时 system prompt。"
            "保留此文件用于审计：可以追溯优化器在最终 program 中固化了哪些示例。 -->"
        )
    else:
        parts.append("## Demos")
        parts.append("")
        parts.append(
            "<!-- 由 MIPROv2 bootstrap 自动选出的 few-shot 示例。"
            "⚠️ 此 section 仍位于 SKILL.md body 内，会随 system prompt 注入 LLM "
            "—— 仅为兼容旧 baseline / A/B 复现而保留；新场景应改用旁路 examples/sample.md。 -->"
        )
    parts.append("")
    for i, demo in enumerate(demos, start=1):
        parts.append(f"### Demo {i}")
        parts.append("```json")
        parts.append(json.dumps(demo, ensure_ascii=False, indent=2))
        parts.append("```")
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def render_optimized_skill_md(
    *,
    compiled: dict[str, Any],
    v05_text: str,
    include_demos: bool = False,
) -> str:
    """Pure function — given the compiled JSON and v0.5 SKILL.md text, return
    the rendered optimized SKILL.md as a string.

    By default the rendered SKILL.md does NOT contain a `## Demos` section.
    Set `include_demos=True` to append demos in-band (legacy behavior, only
    for A/B comparison against the v1-with-demos baseline).

    Pulled out so it's unit-testable without touching disk.
    """
    instructions, demos = _extract_instructions_and_demos(compiled)
    if not instructions.strip():
        raise ValueError(
            "compiled program has empty instructions — refusing to write a "
            "SKILL.md with no body. Check that MIPROv2.compile() actually ran."
        )

    fm_v05, _v05_body = _split_v05_frontmatter(v05_text)

    description, body = _split_instruction_to_description_and_body(instructions)

    # Build the new frontmatter: copy v0.5 wholesale, then overlay the
    # optimizer's description. Locked keys (everything except `description`)
    # come from v0.5 unchanged.
    fm_out: dict[str, Any] = dict(fm_v05)
    if description:
        fm_out["description"] = description

    # Unknown keys appearing in v0.5 are preserved (frontmatter shape varies
    # across openclaw skills; we don't enumerate, just copy).
    rewritten = set(fm_out) & _REWRITABLE_FRONTMATTER_KEYS
    if rewritten - {"description"}:
        # Defensive: the rewritable set is currently {description} only.
        logger.warning("rewrote unexpected frontmatter keys: %s", rewritten)

    fm_yaml = yaml.safe_dump(fm_out, allow_unicode=True, sort_keys=False).strip()

    parts: list[str] = [_FRONTMATTER_DELIM, fm_yaml, _FRONTMATTER_DELIM, "", body.rstrip(), ""]
    if include_demos:
        demos_block = _render_demos_block(demos, standalone=False)
        if demos_block:
            parts.append("")
            parts.append(demos_block.rstrip())
            parts.append("")
    return "\n".join(parts)


def render_examples_sidecar(compiled: dict[str, Any]) -> str:
    """Render the standalone `examples/sample.md` file from compiled demos.

    Returns "" when there are no demos — caller should skip writing in that
    case so we don't litter the artifact dir with empty files.
    """
    _instructions, demos = _extract_instructions_and_demos(compiled)
    return _render_demos_block(demos, standalone=True)


def dump(
    *,
    program_json: Path,
    output: Path,
    skill_v05_path: Path = SKILL_V05_PATH,
    include_demos: bool = False,
    examples_out: Path | None = None,
) -> Path:
    """Read compiled program JSON, render the optimized SKILL.md, write it.

    `examples_out` (optional): when set AND the compiled program has demos,
    render `examples/sample.md`-style sidecar to that path. Pass None to
    suppress the sidecar entirely.

    `include_demos`: legacy in-band rendering. When True, demos are also
    appended to SKILL.md as a `## Demos` section — only set this if you need
    to reproduce the v1-with-demos baseline; new runs should leave it False.

    Returns the SKILL.md output path on success.
    """
    compiled = _load_compiled(program_json)
    v05_text = skill_v05_path.read_text(encoding="utf-8")
    rendered = render_optimized_skill_md(
        compiled=compiled, v05_text=v05_text, include_demos=include_demos
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    logger.info("wrote %s (%d bytes)", output, len(rendered.encode("utf-8")))

    if examples_out is not None:
        sidecar = render_examples_sidecar(compiled)
        if sidecar:
            examples_out.parent.mkdir(parents=True, exist_ok=True)
            examples_out.write_text(sidecar, encoding="utf-8")
            logger.info("wrote sidecar %s (%d bytes)", examples_out, len(sidecar.encode("utf-8")))
        else:
            logger.info("compiled program has no demos — skipping %s", examples_out)

    return output


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program-json", type=Path, default=DEFAULT_PROGRAM_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skill-v05", type=Path, default=SKILL_V05_PATH)
    parser.add_argument(
        "--include-demos",
        action="store_true",
        help="Append a `## Demos` section to SKILL.md (legacy in-band mode). "
        "The harness streams the entire SKILL.md as system prompt, so this "
        "inflates prompt length and implicitly few-shots the LLM. Only enable "
        "for A/B reproduction against the v1-with-demos baseline.",
    )
    parser.add_argument(
        "--examples-out",
        type=str,
        default=str(DEFAULT_EXAMPLES_OUT),
        help="Path to write the sidecar examples/sample.md (audit-only, never "
        "touched by the harness). Pass an empty string to suppress.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s — %(message)s")
    examples_out = Path(args.examples_out) if args.examples_out else None
    out = dump(
        program_json=args.program_json,
        output=args.output,
        skill_v05_path=args.skill_v05,
        include_demos=args.include_demos,
        examples_out=examples_out,
    )
    print(str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
