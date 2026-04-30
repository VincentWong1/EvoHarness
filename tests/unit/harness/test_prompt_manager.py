"""Tests for PromptManager."""

from __future__ import annotations

import json
from pathlib import Path

from self_deep_agents.harness.prompts.manager import PromptManager


def test_get_system_prompt_renders_template():
    pm = PromptManager()
    result = pm.get_prompt("system")
    assert "helpful AI assistant" in result


def test_get_planner_prompt_renders_template():
    pm = PromptManager()
    result = pm.get_prompt("planner")
    assert "Analyze the user's request" in result


def test_get_prompt_with_tools_context():
    pm = PromptManager()
    tools = [{"name": "search", "description": "Search the web"}]
    result = pm.get_prompt("system", tools=tools)
    assert "search" in result
    assert "Search the web" in result


def test_missing_template_returns_empty():
    pm = PromptManager()
    result = pm.get_prompt("nonexistent_template_xyz")
    assert result == ""


def test_load_artifacts_overrides_template(tmp_path: Path):
    artifact_dir = tmp_path / "prompts"
    artifact_dir.mkdir()
    artifact_file = artifact_dir / "planner.json"
    artifact_file.write_text(
        json.dumps(
            {
                "node_name": "planner",
                "system_prompt": "Optimized planner prompt",
                "optimizer": "miprov2",
                "metric_score": 0.95,
            }
        )
    )

    pm = PromptManager()
    pm.load_artifacts(artifact_dir)

    result = pm.get_prompt("planner")
    assert result == "Optimized planner prompt"


def test_load_artifacts_nonexistent_dir():
    pm = PromptManager()
    pm.load_artifacts("/nonexistent/path/xyz")
    assert pm.list_optimized() == []


def test_list_templates():
    pm = PromptManager()
    templates = pm.list_templates()
    assert "system" in templates
    assert "planner" in templates
    assert "verifier" in templates


def test_set_inline_overrides_template():
    """D2.4 seam: inject candidate SKILL.md text as the system prompt."""
    pm = PromptManager()
    pm.set_inline("system", "INLINE SKILL CONTENT")
    assert pm.get_prompt("system") == "INLINE SKILL CONTENT"
    # Listing should pick it up
    assert "system" in pm.list_optimized()
