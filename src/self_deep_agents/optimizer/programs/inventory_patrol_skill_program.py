"""Single-Signature DSPy program for SKILL.md-level MIPROv2 optimization (Phase E1).

Why this exists
---------------
Phase E pivoted (per `/Users/wigi/.claude/plans/composed-toasting-pixel.md`)
from the original split-Signature approach (`inventory_patrol.py` —
SelectRequiredGroups + EnumerateGroupSkus + StockAlertDecision) to MIPROv2
auto-optimization of the WHOLE SKILL.md prompt text. MIPROv2's optimization
operation is "rewrite the Signature instructions (= docstring) and bootstrap
demos". So the optimization surface for SKILL.md body becomes:

    InventoryPatrolSkillSignature.__doc__   ← MIPROv2 rewrites this
    InventoryPatrolSkillProgram.demos       ← MIPROv2 bootstraps these

The initial docstring is loaded from `data/inventory_patrol/skill_v0.5.md`
body so the very first MIPROv2 candidate equals "v0.5 baseline".

What this is NOT
----------------
- NOT the LangGraph harness execution path. The runner still drives the real
  tool-calling loop via the LangGraph harness; this Module is consumed
  POST-harness by E2's runner update (program=InventoryPatrolSkillProgram()
  pred-extraction mode). See plan §E2.
- NOT a replacement for `inventory_patrol.py`. The 3-Signature split program
  stays as a Phase-2 finetune asset (see plan "保持不变" section).

Frontmatter description handling
--------------------------------
SKILL.md routing reads `frontmatter.description` (NOT body). MIPROv2 only
proposes a single `instructions` string; we split it via
`_split_instruction_to_description_and_body` so the same compiled program
can drive BOTH:
    - body  (system-prompt context for harness)
    - description (router-time skill selection)
Split policy (deliberately simple — testable, reversible):
    - First line (or first sentence ending in 。/./?/!), capped at 80 chars
      → description.
    - Everything else → body.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import dspy


REPO_ROOT = Path(__file__).resolve().parents[4]
SKILL_V05_PATH = REPO_ROOT / "data" / "inventory_patrol" / "skill_v0.5.md"

DESCRIPTION_MAX_CHARS = 80


def _strip_frontmatter(text: str) -> tuple[str, str]:
    """Split a markdown file with `---` frontmatter into (frontmatter, body).

    Returns ("", text) if no frontmatter is present. Frontmatter does NOT
    include the surrounding `---` lines.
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


def load_v05_skill_body() -> str:
    """Read v0.5 SKILL.md and return the body (frontmatter stripped)."""
    text = SKILL_V05_PATH.read_text(encoding="utf-8")
    _, body = _strip_frontmatter(text)
    return body.strip()


_SENTENCE_END_RE = re.compile(r"[。.!?！？]")
_MD_HEADER_RE = re.compile(r"^#{1,6}\s")


def _first_prose_line(text: str) -> str:
    """Walk lines top-to-bottom, return the first non-empty line that is NOT
    a markdown header (`#`, `##`, ...). Falls back to the first non-empty
    line if every line is a header. Returns "" if no non-empty line exists.
    """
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
    - description = first prose line (skipping leading markdown headers like
      `# 必选品库存巡检`), OR the substring up to the first sentence
      terminator (。.?!！？), whichever yields a shorter non-empty result.
      Capped at `max_chars` characters.
    - body = the FULL original instruction (description is a *summary*, not
      a removed prefix). This way MIPROv2's instruction text remains the
      single source of truth for the harness system prompt; the description
      is just a routing-only projection.
    - Empty input → ("", "").

    Why skip headers: MIPROv2-proposed instructions typically start with an
    H1 like `# 必选品库存巡检`. A bare header is useless to the SkillRouter
    (the candidate name itself already conveys this), so we skip past it to
    the first prose line ("通过 napos-cli 巡检...").

    Examples:
        "# 必选品库存巡检\\n通过 napos-cli 巡检必选品库存。详细步骤..."  →
            description="通过 napos-cli 巡检必选品库存"

        "do X\\nthen do Y\\nfinally Z"  →
            description="do X"
            body="do X\\nthen do Y\\nfinally Z"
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


class InventoryPatrolSkillSignature(dspy.Signature):
    """PLACEHOLDER — overwritten at module import via load_v05_skill_body().

    The real instruction text comes from v0.5 SKILL.md body. MIPROv2's
    `compile()` will overwrite `signature.instructions` with optimizer-
    proposed candidates; the value here just guarantees we never run with
    empty instructions if v0.5 file is missing.
    """

    user_query: str = dspy.InputField(
        desc="商家原始自然语言诉求（routing 后送入 inventory_patrol 的请求文本）。",
    )
    merchant_state: dict = dspy.InputField(
        desc=(
            "商家当前状态快照，至少包含 shop_id / 菜单分组等元信息。"
            "对应 eval_set context.merchant_state 字段。"
        ),
    )
    queried_skus: list[str] = dspy.OutputField(
        desc=(
            "REQUIRED 必选品分组下被巡检的 SKU 名称列表（去重，保持原顺序）。"
            "若不存在 REQUIRED 分组应返回空列表。"
        ),
    )
    queried_inventory: dict[str, Any] = dspy.OutputField(
        desc=(
            "skuName → 库存(stock) 的映射；缺失/无效时填 null。键集合应等于 queried_skus。"
        ),
    )
    alerts: list[dict] = dspy.OutputField(
        desc=(
            "需告警的 SKU 列表，每项形如 "
            "{skuName, stock, maxStock}；触发条件：stock < maxStock × 10% 且 maxStock > 0。"
            "无告警返回空列表。"
        ),
    )


# Inject v0.5 body as the initial instructions. Done at import time so the
# Signature class always reflects the v0.5 baseline; MIPROv2 will overwrite
# `program.skill.signature` via `with_instructions(...)` per candidate.
try:
    _V05_BODY = load_v05_skill_body()
    if _V05_BODY:
        InventoryPatrolSkillSignature = InventoryPatrolSkillSignature.with_instructions(_V05_BODY)
except FileNotFoundError:
    # Tolerate missing file at import — tests for split helper / structure
    # don't require the real body.
    pass


class InventoryPatrolSkillProgram(dspy.Module):
    """SKILL.md-as-Program: a thin dspy.Predict over InventoryPatrolSkillSignature.

    Optimization surface for MIPROv2:
        - self.skill.signature.instructions → SKILL.md body
        - self.skill.demos                  → bootstrapped few-shot examples

    `current_description` is a **derived property**, NOT a sidecar field.
    It re-reads `self.skill.signature.instructions` on every access. This
    matters because MIPROv2 mutates the signature in-place via
    `predictor.signature = updated_signature` (see dspy/teleprompt/utils.py
    `set_signature`) — it does NOT call any setter on this Program. If we
    cached the description in __init__, every candidate would route with
    v0.5's description and the routing gate would be vacuous.

    NOT involved in tool calling: MIPROv2's per-candidate eval calls
    `program(user_query=..., merchant_state=...)` and reads the structured
    fields off the prediction. The actual tool-call loop stays in the
    LangGraph harness; this Module is the optimization surface only.
    """

    def __init__(self) -> None:
        super().__init__()
        self.skill = dspy.Predict(InventoryPatrolSkillSignature)

    @property
    def current_description(self) -> str:
        """Routing-time projection of the current signature instructions.
        Derived live, so MIPROv2's in-place signature mutation is visible
        without any sync ceremony."""
        description, _ = _split_instruction_to_description_and_body(
            self.skill.signature.instructions or ""
        )
        return description

    def set_instructions(self, instructions: str) -> None:
        """Apply a new instruction string (e.g. a hand-built candidate).

        MIPROv2 does NOT call this — it sets `self.skill.signature` directly.
        Kept for ad-hoc / testing use where you want the same one-call
        ergonomics as the older API. `current_description` updates
        automatically because it's now a property.
        """
        _, body = _split_instruction_to_description_and_body(instructions)
        self.skill.signature = self.skill.signature.with_instructions(body)

    def forward(
        self,
        user_query: str,
        merchant_state: dict,
    ) -> dspy.Prediction:
        return self.skill(user_query=user_query, merchant_state=merchant_state)


__all__ = [
    "InventoryPatrolSkillSignature",
    "InventoryPatrolSkillProgram",
    "DESCRIPTION_MAX_CHARS",
    "load_v05_skill_body",
    "_split_instruction_to_description_and_body",
    "_strip_frontmatter",
    "_first_prose_line",
]
