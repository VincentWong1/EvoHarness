"""Shared fixtures for optimizer/* framework tests.

`FakeAdapter` is the minimal SkillAdapter implementation that exercises every
Protocol method against trivial domain semantics:

    case shape   : {"case_id": ..., "q": <str>, "want_items": [<str>], "want_map": {<str>: <int>}}
    inputs       : {"user_query": case["q"]}
    gold         : {"expected_items": case["want_items"], "expected_map": case["want_map"]}
    pred (from harness) : framework runner attaches tool_call_count / wall_ms /
                          routed_skill / routing_failure_mode + adapter's
                          extract_pred returns {"got_items": [], "got_map": {}}

This is deliberately non-isomorphic to inventory_patrol's domain shape — the
goal is to prove framework code doesn't accidentally depend on
`expected_must_have_skus` / `queried_skus` field names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dspy
import pytest
from langchain_core.tools import BaseTool

from self_deep_agents.optimizer.adapter import (
    ExpansionDim,
    HarnessOutput,
    SkillAdapter,
)


class _FakeSig(dspy.Signature):
    """Trivial Signature for FakeAdapter."""

    user_query: str = dspy.InputField()
    got_items: list[str] = dspy.OutputField()
    got_map: dict[str, int] = dspy.OutputField()


class FakeAdapter:
    """Minimal SkillAdapter for framework-layer smoke tests."""

    @property
    def name(self) -> str:
        return "fake_skill"

    def extract_inputs(self, case: dict[str, Any]) -> dict[str, Any]:
        return {"user_query": case.get("q", "")}

    def extract_gold(self, case: dict[str, Any]) -> dict[str, Any]:
        return {
            "expected_items": list(case.get("want_items") or []),
            "expected_map": dict(case.get("want_map") or {}),
            "expected_skill": case.get("expected_skill"),
        }

    def recall_fields(self) -> tuple[str, str]:
        return "expected_items", "got_items"

    def accuracy_fields(self) -> tuple[str, str]:
        return "expected_map", "got_map"

    def extract_pred(self, harness_output: HarnessOutput) -> dict[str, Any]:
        # Pull domain fields out of final_reply by convention. Tests provide
        # the reply they want; we just echo whatever's present.
        return {
            "got_items": list(getattr(harness_output, "_got_items", []) or []),
            "got_map": dict(getattr(harness_output, "_got_map", {}) or {}),
        }

    def stratum_key(self, case: dict[str, Any]) -> str:
        return f"k:{case.get('bucket', 'default')}"

    def archetype(self, case_id: str) -> str:
        # Convention: case_id like "fake_<archetype>_<n>"
        parts = (case_id or "").split("_")
        return parts[1] if len(parts) >= 3 else "unknown"

    def dspy_signature(self) -> type[dspy.Signature]:
        return _FakeSig

    def harness_tools(self, case: dict[str, Any]) -> list[BaseTool]:
        return []

    def expansion_dimensions(self) -> list[ExpansionDim]:
        return []

    def default_eval_set_path(self) -> Path | None:
        return None


@pytest.fixture
def fake_adapter() -> SkillAdapter:
    return FakeAdapter()
