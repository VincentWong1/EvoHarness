"""Schemas for Langfuse trace data consumed by the Optimizer layer.

Defines the normalized format for traces exported from Langfuse
and transformed into DSPy Examples.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class TraceRecord(BaseModel):
    """A single trace record exported from Langfuse, normalized for DSPy consumption."""

    trace_id: str
    input_text: str
    output_text: str
    intermediate_steps: list[dict] = []
    feedback_score: float | None = None
    model: str = ""
    latency_ms: int = 0
    token_count: dict[str, int] = {}
    tags: list[str] = []
    created_at: datetime = datetime.now()


class TraceDataset(BaseModel):
    """A collection of traces ready for DSPy optimization."""

    records: list[TraceRecord] = []
    exported_at: datetime = datetime.now()
    langfuse_project: str = ""
    filters_applied: dict = {}
