"""Configuration loader: merges YAML base + environment overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from self_deep_agents.config.models import AgentConfig


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _find_config_dir() -> Path:
    """Find the config directory, searching from CWD upward."""
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        config_dir = parent / "config"
        if (config_dir / "settings.yaml").exists():
            return config_dir
    return cwd / "config"


def load_config(env: str = "dev", config_dir: Path | None = None) -> AgentConfig:
    """
    Load configuration by merging:
    1. config/settings.yaml (base)
    2. config/settings.{env}.yaml (environment overrides)
    3. Environment variables (secrets, final overrides via SDA_ prefix)
    """
    if config_dir is None:
        config_dir = _find_config_dir()

    base_path = config_dir / "settings.yaml"
    if base_path.exists():
        with open(base_path) as f:
            base = yaml.safe_load(f) or {}
    else:
        base = {}

    override_path = config_dir / f"settings.{env}.yaml"
    if override_path.exists():
        with open(override_path) as f:
            overrides = yaml.safe_load(f) or {}
        base = _deep_merge(base, overrides)

    return AgentConfig(**base)
