"""Schemas for optimization artifacts flowing from Optimizer → Harness.

The Optimizer layer produces these artifacts; the Harness layer consumes them.
Neither layer imports from the other — both import from contracts.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class OptimizedPrompt(BaseModel):
    """A prompt produced by DSPy optimizer (MIPROv2, manual, etc.)."""

    node_name: str
    system_prompt: str
    optimizer: str
    metric_score: float
    optimized_at: datetime
    metadata: dict = {}


class FewShotSet(BaseModel):
    """A set of few-shot examples produced by BootstrapFewShot."""

    node_name: str
    examples: list[dict]
    optimizer: str
    metric_score: float
    optimized_at: datetime


class CompiledSkill(BaseModel):
    """A SKILL.md document compiled from optimization results."""

    skill_name: str
    content: str
    source_examples: int
    compiled_at: datetime


class ArtifactManifest(BaseModel):
    """Top-level manifest tracking all active optimization artifacts."""

    version: str = "0.1.0"
    prompts: list[OptimizedPrompt] = []
    fewshot_sets: list[FewShotSet] = []
    skills: list[CompiledSkill] = []
    guardrail_rules: list[str] = []
    active_finetune_model: str | None = None
