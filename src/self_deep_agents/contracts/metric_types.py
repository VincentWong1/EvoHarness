"""Metric protocol and result types shared by both layers.

The Optimizer uses metrics for DSPy evaluation; the Harness uses
the same protocol for runtime guardrail checks.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel


class MetricResult(BaseModel):
    """Structured result from a metric evaluation."""

    score: float
    passed: bool
    details: dict[str, Any] = {}


@runtime_checkable
class Metric(Protocol):
    """Protocol that all metrics implement. DSPy-compatible signature."""

    name: str
    threshold: float

    def __call__(self, example: Any, prediction: Any, trace: Any = None) -> float:
        """Return score between 0.0 and 1.0."""
        ...
