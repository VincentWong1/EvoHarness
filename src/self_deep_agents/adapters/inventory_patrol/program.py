"""inventory_patrol DSPy Signature for SKILL.md-level MIPROv2 optimization.

Why this exists
---------------
The framework (`optimizer/programs/framework.py`) provides the generic
SkillProgram + markdown helpers (`_strip_frontmatter`,
`_split_instruction_to_description_and_body`). The inventory_patrol-specific
piece is:
    1. The Signature subclass (input/output field schema + descriptions).
    2. Loading v0.5 SKILL.md body as the initial `instructions` so the very
       first MIPROv2 candidate equals "v0.5 baseline".

The Module subclass (`InventoryPatrolSkillProgram`) is no longer needed —
`programs/framework.make_dspy_program(adapter)` builds an equivalent
generic Module parameterized on `adapter.dspy_signature()`. The legacy
class stays accessible via the deprecated optimizer/programs/inventory_patrol_skill_program.py
shim for callers (run_baseline.py / optimize_inventory_patrol.py) that still
construct it directly.

Frontmatter description handling lives in `programs/framework.py` —
SkillProgram.current_description re-derives from the live signature on
every access so MIPROv2's in-place mutation is visible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dspy

from self_deep_agents.optimizer.programs.framework import _strip_frontmatter


_REPO_ROOT = Path(__file__).resolve().parents[4]
SKILL_V05_PATH = _REPO_ROOT / "data" / "inventory_patrol" / "skill_v0.5.md"


def load_v05_skill_body() -> str:
    """Read v0.5 SKILL.md and return the body (frontmatter stripped)."""
    text = SKILL_V05_PATH.read_text(encoding="utf-8")
    _, body = _strip_frontmatter(text)
    return body.strip()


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


__all__ = [
    "InventoryPatrolSkillSignature",
    "SKILL_V05_PATH",
    "load_v05_skill_body",
]
