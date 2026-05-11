"""Tests for the skill router (frontmatter discovery + LLM pick + decision).

The pure helpers (`parse_frontmatter`, `discover_candidates`,
`build_routing_prompt`, `parse_router_output`) are exercised directly. The
async `SkillRouter.route()` is driven by a `GenericFakeChatModel` so we can
script the model's pick without touching the real LLM.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from self_deep_agents.contracts.routing_taxonomy import RoutingFailureMode
from self_deep_agents.harness.router.skill_router import (
    NO_MATCH_TOKEN,
    SkillCandidate,
    SkillRouter,
    build_routing_prompt,
    discover_candidates,
    parse_frontmatter,
    parse_router_output,
)


# ---------------------------------------------------------------------------
# parse_frontmatter
# ---------------------------------------------------------------------------


class TestParseFrontmatter:
    def test_basic(self):
        text = "---\nname: foo\ndescription: bar\n---\n\nbody"
        fm = parse_frontmatter(text)
        assert fm == {"name": "foo", "description": "bar"}

    def test_no_frontmatter_returns_none(self):
        assert parse_frontmatter("# heading only") is None

    def test_unterminated_frontmatter_returns_none(self):
        assert parse_frontmatter("---\nname: foo\nbody never closes") is None

    def test_extra_fields_preserved(self):
        text = "---\nname: x\ndescription: y\ntags: [a, b]\n---\n"
        fm = parse_frontmatter(text)
        assert fm == {"name": "x", "description": "y", "tags": ["a", "b"]}

    def test_malformed_yaml_returns_none(self):
        # Tab in YAML is illegal; safe_load raises.
        text = "---\n\tname: bad\n---\n"
        assert parse_frontmatter(text) is None


# ---------------------------------------------------------------------------
# discover_candidates
# ---------------------------------------------------------------------------


def _write_skill(root: Path, dirname: str, frontmatter: str, filename: str = "SKILL.md") -> Path:
    skill_dir = root / dirname
    skill_dir.mkdir(parents=True, exist_ok=True)
    p = skill_dir / filename
    p.write_text(frontmatter + "\n\nbody content\n", encoding="utf-8")
    return p


class TestDiscoverCandidates:
    def test_collects_well_formed_skills(self, tmp_path):
        _write_skill(tmp_path, "alpha", "---\nname: alpha\ndescription: 处理 A\n---")
        _write_skill(tmp_path, "beta", "---\nname: beta\ndescription: 处理 B\n---")
        cands = discover_candidates(tmp_path)
        names = {c.name for c in cands}
        assert names == {"alpha", "beta"}

    def test_filters_todo_description(self, tmp_path):
        _write_skill(tmp_path, "good", "---\nname: good\ndescription: real desc\n---")
        _write_skill(
            tmp_path,
            "bad",
            "---\nname: bad\ndescription: [TODO: fill this in later]\n---",
        )
        cands = discover_candidates(tmp_path)
        assert [c.name for c in cands] == ["good"]

    def test_filters_empty_description(self, tmp_path):
        _write_skill(tmp_path, "noempty", "---\nname: noempty\ndescription: \n---")
        assert discover_candidates(tmp_path) == []

    def test_accepts_lowercase_skill_md(self, tmp_path):
        _write_skill(
            tmp_path,
            "lower",
            "---\nname: lower\ndescription: 巡检\n---",
            filename="skill.md",
        )
        cands = discover_candidates(tmp_path)
        assert [c.name for c in cands] == ["lower"]

    def test_skips_dirs_without_skill_file(self, tmp_path):
        (tmp_path / "empty_dir").mkdir()
        _write_skill(tmp_path, "ok", "---\nname: ok\ndescription: ok\n---")
        cands = discover_candidates(tmp_path)
        assert [c.name for c in cands] == ["ok"]

    def test_missing_root_returns_empty(self, tmp_path):
        assert discover_candidates(tmp_path / "does_not_exist") == []


# ---------------------------------------------------------------------------
# build_routing_prompt
# ---------------------------------------------------------------------------


def _make_candidate(name: str, desc: str = "desc", path: Path = Path("/dev/null")) -> SkillCandidate:
    return SkillCandidate(name=name, description=desc, skill_path=path)


class TestBuildRoutingPrompt:
    def test_two_messages_system_then_human(self):
        msgs = build_routing_prompt(
            [_make_candidate("a", "处理 A"), _make_candidate("b", "处理 B")],
            "用户请求 X",
        )
        assert len(msgs) == 2
        assert msgs[0].type == "system"
        assert msgs[1].type == "human"

    def test_human_includes_each_candidate_and_query(self):
        msgs = build_routing_prompt(
            [_make_candidate("alpha", "处理 A"), _make_candidate("beta", "处理 B")],
            "查询 Q",
        )
        body = msgs[1].content
        assert "alpha: 处理 A" in body
        assert "beta: 处理 B" in body
        assert "查询 Q" in body

    def test_empty_candidate_list_renders_placeholder(self):
        msgs = build_routing_prompt([], "any query")
        assert "无可用 skill" in msgs[1].content


# ---------------------------------------------------------------------------
# parse_router_output
# ---------------------------------------------------------------------------


class TestParseRouterOutput:
    def setup_method(self):
        self.cands = [
            _make_candidate("inventory_patrol", path=Path("/x/inv")),
            _make_candidate("merchant_negative_review_handle", path=Path("/x/neg")),
        ]

    def test_exact_name(self):
        name, path = parse_router_output("inventory_patrol", self.cands)
        assert name == "inventory_patrol"
        assert path == Path("/x/inv")

    def test_substring_match(self):
        # Model wraps with formatting; we should still recover.
        name, _ = parse_router_output("Selected: inventory_patrol.", self.cands)
        assert name == "inventory_patrol"

    def test_longest_match_wins(self):
        # If a hypothetical short-prefix candidate existed, the longer name
        # should still be picked. Here verify with overlapping names.
        cands = [
            _make_candidate("merchant", path=Path("/p/short")),
            _make_candidate(
                "merchant_negative_review_handle", path=Path("/p/long")
            ),
        ]
        name, path = parse_router_output(
            "Selected: merchant_negative_review_handle", cands
        )
        assert name == "merchant_negative_review_handle"
        assert path == Path("/p/long")

    def test_none_token(self):
        assert parse_router_output(NO_MATCH_TOKEN, self.cands) == (None, None)

    def test_none_in_sentence(self):
        assert parse_router_output("NONE", self.cands) == (None, None)

    def test_empty_output(self):
        assert parse_router_output("", self.cands) == (None, None)
        assert parse_router_output("   ", self.cands) == (None, None)

    def test_unrecognised_name(self):
        assert parse_router_output("some_other_skill", self.cands) == (None, None)


# ---------------------------------------------------------------------------
# SkillRouter.route() — end-to-end with FakeChatModel
# ---------------------------------------------------------------------------


def _llm_returning(text: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=text)]))


class TestSkillRouterRoute:
    def setup_method(self):
        self.cands = [
            _make_candidate("inventory_patrol", "巡检必选品库存", Path("/x/inv")),
            _make_candidate(
                "merchant_negative_review_handle",
                "处理当前商家未回复差评",
                Path("/x/neg"),
            ),
        ]
        self.router = SkillRouter(self.cands)

    @pytest.mark.asyncio
    async def test_correct_pick_no_failure(self):
        llm = _llm_returning("inventory_patrol")
        decision = await self.router.route(
            user_query="帮我巡检库存",
            llm=llm,
            expected_skill="inventory_patrol",
        )
        assert decision.selected_name == "inventory_patrol"
        assert decision.selected_path == Path("/x/inv")
        assert decision.failure_mode is None

    @pytest.mark.asyncio
    async def test_wrong_pick_flagged(self):
        llm = _llm_returning("merchant_negative_review_handle")
        decision = await self.router.route(
            user_query="帮我巡检库存",
            llm=llm,
            expected_skill="inventory_patrol",
        )
        assert decision.selected_name == "merchant_negative_review_handle"
        assert decision.failure_mode is RoutingFailureMode.WRONG_SKILL_SELECTED

    @pytest.mark.asyncio
    async def test_no_match_flagged(self):
        llm = _llm_returning(NO_MATCH_TOKEN)
        decision = await self.router.route(
            user_query="完全不相干的问题",
            llm=llm,
            expected_skill="inventory_patrol",
        )
        assert decision.selected_name is None
        assert decision.failure_mode is RoutingFailureMode.NO_SKILL_MATCHED

    @pytest.mark.asyncio
    async def test_no_expectation_no_failure(self):
        llm = _llm_returning("merchant_negative_review_handle")
        decision = await self.router.route(
            user_query="处理差评",
            llm=llm,
            expected_skill=None,
        )
        # No expected → no judgement, regardless of pick.
        assert decision.failure_mode is None
        assert decision.selected_name == "merchant_negative_review_handle"

    def test_constructor_rejects_empty_candidates(self):
        with pytest.raises(ValueError):
            SkillRouter([])

    def test_get_skill_text_reads_file(self, tmp_path):
        sk = tmp_path / "x.md"
        sk.write_text("body123", encoding="utf-8")
        router = SkillRouter([_make_candidate("x", path=sk)])
        assert router.get_skill_text("x") == "body123"

    def test_get_skill_text_unknown_raises(self, tmp_path):
        router = SkillRouter([_make_candidate("x", path=tmp_path / "x.md")])
        with pytest.raises(KeyError):
            router.get_skill_text("nope")
