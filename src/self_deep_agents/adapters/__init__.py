"""Adapter registry: maps skill names to concrete `SkillAdapter` instances.

Adding a new adapter:
    1. Create `src/self_deep_agents/adapters/<skill_name>/` with the
       per-skill modules (metric.py / runner.py / dataset.py / program.py
       / expansion_dims.py / adapter.py — see inventory_patrol for the
       reference shape).
    2. Implement the `SkillAdapter` Protocol on the adapter class.
    3. Register the instance below by adding an entry to ADAPTER_REGISTRY.

Phase 2 will swap this manual registry for plugin entry_points (per plan
`composed-toasting-pixel.md` — deferred until a second adapter exists).
"""

from __future__ import annotations

from self_deep_agents.optimizer.adapter import SkillAdapter

from .inventory_patrol import InventoryPatrolAdapter


ADAPTER_REGISTRY: dict[str, SkillAdapter] = {
    "inventory_patrol": InventoryPatrolAdapter(),
}


def get_adapter(skill_name: str) -> SkillAdapter:
    """Resolve a skill name to its `SkillAdapter` instance.

    Raises KeyError with the available names listed when the skill is
    unknown — gives a useful error in optimize_skill.py / run_baseline.py
    when callers typo the --skill-name flag.
    """
    if skill_name not in ADAPTER_REGISTRY:
        available = sorted(ADAPTER_REGISTRY)
        raise KeyError(
            f"unknown skill_name {skill_name!r}; available: {available}"
        )
    return ADAPTER_REGISTRY[skill_name]


__all__ = ["ADAPTER_REGISTRY", "get_adapter"]
