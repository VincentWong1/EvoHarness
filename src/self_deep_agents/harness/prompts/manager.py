"""PromptManager: loads base Jinja2 templates and overlays DSPy-optimized prompts.

Priority: DSPy-optimized artifact > base template.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = Path(__file__).parent / "templates"


class PromptManager:
    """Manages prompt templates with optional DSPy optimization overlay.

    Usage:
        pm = PromptManager()
        pm.load_artifacts("artifacts/prompts")   # load optimized overrides
        system_prompt = pm.get_prompt("system", tools=[...])
    """

    def __init__(self, templates_dir: Path | None = None) -> None:
        self._templates_dir = templates_dir or _TEMPLATES_DIR
        self._env = Environment(
            loader=FileSystemLoader(str(self._templates_dir)),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._optimized: dict[str, str] = {}

    def load_artifacts(self, artifact_dir: str | Path) -> None:
        """Load DSPy-optimized prompts from the artifact directory.

        Each JSON file should match the OptimizedPrompt schema:
        {"node_name": "planner", "system_prompt": "...", ...}
        """
        artifact_path = Path(artifact_dir)
        if not artifact_path.exists():
            logger.debug("Artifact directory %s does not exist, skipping", artifact_path)
            return

        for f in artifact_path.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                node_name = data.get("node_name", "")
                prompt_text = data.get("system_prompt", "")
                if node_name and prompt_text:
                    self._optimized[node_name] = prompt_text
                    logger.info(
                        "Loaded optimized prompt for '%s' (score=%.3f, optimizer=%s)",
                        node_name,
                        data.get("metric_score", 0),
                        data.get("optimizer", "unknown"),
                    )
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Failed to load artifact %s: %s", f, e)

    def set_inline(self, name: str, text: str) -> None:
        """Override a prompt with literal text (highest priority).

        Same precedence as DSPy-optimized artifacts — the lookup in
        `get_prompt` checks `_optimized` first, so any later
        `load_artifacts` call would clobber this. Use this seam when a
        runner needs to inject a candidate SKILL.md as the system prompt
        for evaluation (Phase D2.4).
        """
        self._optimized[name] = text

    def get_prompt(self, name: str, **context: Any) -> str:
        """Get a prompt by name.

        If a DSPy-optimized version (or `set_inline` override) exists for
        this node, return it. Otherwise render the Jinja2 template with
        the given context.

        Args:
            name: Template name (without .txt extension), e.g. "system", "planner".
            **context: Variables passed to the Jinja2 template.

        Returns:
            The rendered prompt string.
        """
        if name in self._optimized:
            return self._optimized[name]

        try:
            template = self._env.get_template(f"{name}.txt")
            return template.render(**context)
        except Exception:
            logger.warning("Template '%s.txt' not found, returning empty string", name)
            return ""

    def list_templates(self) -> list[str]:
        """List available base template names (without .txt extension)."""
        return [p.stem for p in self._templates_dir.glob("*.txt")]

    def list_optimized(self) -> list[str]:
        """List node names that have DSPy-optimized overrides."""
        return list(self._optimized.keys())
