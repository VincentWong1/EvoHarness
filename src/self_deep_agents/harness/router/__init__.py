"""Skill router — pre-execution layer that picks one skill from a candidate set.

Mirrors the routing step Claude Code performs in production: when multiple
skills are loaded, the model first sees each skill's frontmatter
(name + description) and selects one to invoke. Only the selected skill's
SKILL.md gets injected into the system prompt for the actual run.

This package exists so the harness eval can detect mis-routing caused by a
wrong `description` (e.g. v0 inventory_patrol's "处理当前商家未回复差评"),
which the previous "skip routing, jam SKILL.md straight in" runner masked.
"""

from self_deep_agents.harness.router.skill_router import (
    RouterDecision,
    SkillCandidate,
    SkillRouter,
    discover_candidates,
    parse_frontmatter,
)

__all__ = [
    "RouterDecision",
    "SkillCandidate",
    "SkillRouter",
    "discover_candidates",
    "parse_frontmatter",
]
