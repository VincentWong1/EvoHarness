"""DSPy program modules mirroring LangGraph nodes.

- `inventory_patrol`: 3-Signature split (Phase-2 finetune asset).
- `inventory_patrol_skill_program`: Single-Signature SKILL.md wrapper used by
  Phase E MIPROv2 to optimize SKILL.md body + frontmatter.description.
"""
from self_deep_agents.optimizer.programs.inventory_patrol_skill_program import (
    InventoryPatrolSkillProgram,
    InventoryPatrolSkillSignature,
)

__all__ = ["InventoryPatrolSkillProgram", "InventoryPatrolSkillSignature"]
