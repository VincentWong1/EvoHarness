"""Shared test fixtures for selfDeepAgents."""

from __future__ import annotations

import pytest

from self_deep_agents.config.models import AgentConfig, LLMConfig, LangfuseConfig


@pytest.fixture
def mock_config() -> AgentConfig:
    """Minimal config for unit tests (Langfuse disabled)."""
    return AgentConfig(
        llm=LLMConfig(provider="openai", model="gpt-4o-mini", temperature=0.0),
        langfuse=LangfuseConfig(enabled=False),
    )
