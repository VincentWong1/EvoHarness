"""SkillRouter — discover skill frontmatter, ask LLM to pick one, return decision.

Pure-function core (`parse_frontmatter`, `discover_candidates`,
`build_routing_prompt`, `parse_router_output`) so the heavy lifting can be
unit-tested without a real LLM. The thin `SkillRouter.route()` wrapper just
calls those plus the model.

Why a dedicated module instead of folding into the existing graph builder:
- The router is conceptually a *separate* phase (Claude Code does it before
  loading the skill). Putting it in `build_graph` would conflate "which
  skill" with "how to run that skill".
- Single-responsibility makes it cheap to unit-test the wrong-pick / no-match
  branches without spinning up a full graph.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from self_deep_agents.contracts.routing_taxonomy import RoutingFailureMode

logger = logging.getLogger(__name__)


# Marker the router prompt instructs the model to use when no candidate fits.
NO_MATCH_TOKEN = "NONE"

# Description placeholder that disqualifies a skill from the candidate set.
# Mirrors the `[TODO: ...]` shape `reply-negative-reviews/SKILL.md` ships with.
_TODO_DESCRIPTION_RE = re.compile(r"^\s*\[\s*TODO\b", re.IGNORECASE)


@dataclass(frozen=True)
class SkillCandidate:
    """One row of the router's candidate table."""

    name: str
    description: str
    skill_path: Path  # absolute path to the skill.md / SKILL.md file


@dataclass(frozen=True)
class RouterDecision:
    """What the router decided for one query."""

    selected_name: str | None
    """Frontmatter `name` of the picked skill, or None if no match."""

    selected_path: Path | None
    """Absolute path to the picked skill.md, or None if no match."""

    raw_output: str
    """Verbatim model output, for debugging mis-parse cases."""

    failure_mode: RoutingFailureMode | None
    """Set iff `evaluate_against_expected` flags this decision as a routing
    failure relative to the case's expected_skill. None means router was
    correct (or no expectation was provided)."""


# ---------------------------------------------------------------------------
# Frontmatter parsing
# ---------------------------------------------------------------------------


_FRONTMATTER_RE = re.compile(
    r"\A---\s*\n(?P<body>.*?)\n---\s*(?:\n|\Z)", re.DOTALL
)


def parse_frontmatter(skill_md_text: str) -> dict[str, object] | None:
    """Pull the YAML frontmatter dict out of a SKILL.md.

    Returns None if no frontmatter is present or the YAML doesn't parse to a
    mapping. We deliberately don't raise — frontmatter shape is heterogeneous
    across the openclaw skill repo, and the caller decides what to do with a
    missing description.
    """
    match = _FRONTMATTER_RE.match(skill_md_text)
    if not match:
        return None
    try:
        loaded = yaml.safe_load(match.group("body"))
    except yaml.YAMLError as e:
        logger.debug("frontmatter YAML parse failed: %s", e)
        return None
    if not isinstance(loaded, dict):
        return None
    return loaded


def _is_unusable_description(desc: str | None) -> bool:
    if not desc or not desc.strip():
        return True
    if _TODO_DESCRIPTION_RE.match(desc):
        return True
    return False


def discover_candidates(skills_root: Path) -> list[SkillCandidate]:
    """Walk `skills_root` and assemble the candidate table.

    Filtering rules (matches the planning answer "剔除 TODO/不完整 skill"):
    - Skip any skill whose frontmatter has no `description` or whose
      description is a `[TODO: ...]` placeholder.
    - Skip directories that don't contain a `skill.md` or `SKILL.md`.

    Filenames vary across the openclaw repo (most use `SKILL.md`, two use
    `skill.md`); we look for both, lowercase first so the inventory_patrol
    entry resolves consistently with the runner's `_resolve_skill_md`.
    """
    candidates: list[SkillCandidate] = []
    if not skills_root.is_dir():
        return candidates

    for child in sorted(skills_root.iterdir()):
        if not child.is_dir():
            continue
        skill_md = None
        for filename in ("skill.md", "SKILL.md"):
            candidate_path = child / filename
            if candidate_path.exists():
                skill_md = candidate_path
                break
        if skill_md is None:
            continue

        try:
            text = skill_md.read_text(encoding="utf-8")
        except OSError as e:
            logger.warning("could not read %s: %s", skill_md, e)
            continue

        fm = parse_frontmatter(text)
        if fm is None:
            logger.debug("no frontmatter in %s, skipping", skill_md)
            continue

        name = fm.get("name")
        description = fm.get("description")
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(description, str):
            continue
        if _is_unusable_description(description):
            logger.debug("skipping %s: TODO/empty description", name)
            continue

        candidates.append(
            SkillCandidate(
                name=name.strip(),
                description=description.strip(),
                skill_path=skill_md.resolve(),
            )
        )

    return candidates


# ---------------------------------------------------------------------------
# Prompting + parsing the router LLM call
# ---------------------------------------------------------------------------


_ROUTER_SYSTEM_PROMPT = """你是技能路由器。给定用户请求和一组可用 skill (含 name 与 description), 你必须从中选出唯一一个最匹配的 skill 来处理该请求。

规则:
- 只输出被选中的 skill 的 name (frontmatter 里的 name 字段),不要任何解释、不要 markdown、不要前后缀。
- 如果没有任何 skill 与用户请求匹配,只输出: {none}
- 即使多个 skill 看似都相关,也只选一个最贴切的,绝不输出多个。
""".strip().format(none=NO_MATCH_TOKEN)


def build_routing_prompt(
    candidates: list[SkillCandidate], user_query: str
) -> list:
    """Build the (system, human) message pair for the router LLM call.

    The candidate list is rendered as a numbered table of `name: description`
    so the model can scan it linearly. We don't include the skill body — that
    goes in the system prompt of the *next* call (after routing).
    """
    if not candidates:
        rows = "(无可用 skill)"
    else:
        rows = "\n".join(
            f"{i + 1}. {c.name}: {c.description}" for i, c in enumerate(candidates)
        )
    human_text = (
        f"可用 skill 列表:\n{rows}\n\n"
        f"用户请求:\n{user_query}\n\n"
        f"请只输出被选中的 skill name (或 {NO_MATCH_TOKEN})。"
    )
    return [SystemMessage(content=_ROUTER_SYSTEM_PROMPT), HumanMessage(content=human_text)]


def parse_router_output(
    raw: str, candidates: list[SkillCandidate]
) -> tuple[str | None, Path | None]:
    """Map raw model output back to a candidate name + path.

    Returns (None, None) if the output is the no-match sentinel, empty, or
    can't be matched to any candidate. We accept any candidate name that
    appears as a substring (case-insensitive) of the raw output to absorb
    minor formatting noise like "selected: inventory_patrol" or trailing
    punctuation. Longest match wins so `merchant_negative_review_handle`
    isn't shadowed by a hypothetical `merchant`.
    """
    text = (raw or "").strip()
    if not text:
        return (None, None)
    upper = text.upper()
    if NO_MATCH_TOKEN in upper.split():
        return (None, None)
    if upper == NO_MATCH_TOKEN:
        return (None, None)

    text_lower = text.lower()
    matched: SkillCandidate | None = None
    for cand in sorted(candidates, key=lambda c: -len(c.name)):
        if cand.name.lower() in text_lower:
            matched = cand
            break
    if matched is None:
        return (None, None)
    return (matched.name, matched.skill_path)


# ---------------------------------------------------------------------------
# SkillRouter wrapper
# ---------------------------------------------------------------------------


class SkillRouter:
    """Thin orchestrator around the pure helpers + a chat model call."""

    def __init__(self, candidates: list[SkillCandidate]) -> None:
        if not candidates:
            raise ValueError("SkillRouter requires at least one candidate")
        self._candidates = list(candidates)
        self._by_name = {c.name: c for c in self._candidates}

    @property
    def candidates(self) -> list[SkillCandidate]:
        return list(self._candidates)

    def candidate_names(self) -> list[str]:
        return [c.name for c in self._candidates]

    async def route(
        self,
        *,
        user_query: str,
        llm: BaseChatModel,
        expected_skill: str | None = None,
    ) -> RouterDecision:
        """Run one routing step. Pure async — no graph, no tool registry.

        Args:
            user_query: The end-user instruction, verbatim.
            llm: A BaseChatModel WITHOUT tools bound — we want a pure text
                completion. (Tool-bound models still work but waste tokens.)
            expected_skill: If provided, used to set `failure_mode` on the
                returned decision (WRONG_SKILL_SELECTED or NO_SKILL_MATCHED).
                Pass None to skip evaluation entirely.
        """
        messages = build_routing_prompt(self._candidates, user_query)
        ai_msg = await llm.ainvoke(messages)
        raw = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        selected_name, selected_path = parse_router_output(raw, self._candidates)

        failure_mode: RoutingFailureMode | None = None
        if expected_skill is not None:
            if selected_name is None:
                failure_mode = RoutingFailureMode.NO_SKILL_MATCHED
            elif selected_name != expected_skill:
                failure_mode = RoutingFailureMode.WRONG_SKILL_SELECTED

        return RouterDecision(
            selected_name=selected_name,
            selected_path=selected_path,
            raw_output=raw,
            failure_mode=failure_mode,
        )

    def get_skill_text(self, name: str) -> str:
        """Read the skill body for a given selected name. Convenience for runners.

        Uses the polymorphic loader so a candidate whose skill_path points at a
        v2 *package directory* (SKILL.md + references/ + …) gets flattened to
        one prompt-ready string, not the raw `IsADirectoryError` of read_text.
        """
        from self_deep_agents.optimizer.skill_package import load_skill_text

        cand = self._by_name.get(name)
        if cand is None:
            raise KeyError(f"skill {name!r} not in candidate set")
        return load_skill_text(cand.skill_path)
