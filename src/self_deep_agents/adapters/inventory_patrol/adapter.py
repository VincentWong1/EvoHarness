"""InventoryPatrolAdapter — concrete SkillAdapter for inventory_patrol.

Wires together the per-skill modules:
- `metric.py`     — recall/accuracy field-name pairs
- `runner.py`     — extract_pred (parses napos-cli tool_call_trace)
- `dataset.py`    — extract_inputs/extract_gold + archetype/stratum_key
                    + DEFAULT_EVAL_SET
- `program.py`    — DSPy Signature subclass
- `expansion_dims.py` — payload-perturbation knobs

Per-case harness tools: builds a fresh `OpenClawCliMock` per case so each
test sees its own merchant_state + injected failure (the mock holds state
internally; reusing one instance across cases would leak fixtures).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dspy
from langchain_core.tools import BaseTool

from self_deep_agents.contracts.failure_taxonomy import FailureMode
from self_deep_agents.harness.tools.openclaw_cli_mock import OpenClawCliMock
from self_deep_agents.optimizer.adapter import ExpansionDim, HarnessOutput

from .dataset import (
    DEFAULT_EVAL_SET,
    archetype as _archetype,
    extract_gold as _extract_gold,
    extract_inputs as _extract_inputs,
    stratum_key as _stratum_key,
)
from .expansion_dims import EXPANSION_DIMS
from .metric import ACCURACY_FIELDS, RECALL_FIELDS
from .program import InventoryPatrolSkillSignature
from .recompute_gold import recompute_gold as _recompute_gold
from .runner import extract_pred as _extract_pred


class InventoryPatrolAdapter:
    """Concrete adapter for the inventory_patrol skill.

    Satisfies `optimizer/adapter.py:SkillAdapter` Protocol. Resolved by
    `adapters/__init__.py:get_adapter("inventory_patrol")`.
    """

    @property
    def name(self) -> str:
        return "inventory_patrol"

    # --- Case schema -------------------------------------------------------

    def extract_inputs(self, case: dict[str, Any]) -> dict[str, Any]:
        return _extract_inputs(case)

    def extract_gold(self, case: dict[str, Any]) -> dict[str, Any]:
        return _extract_gold(case)

    # --- Metric field declarations ----------------------------------------

    def recall_fields(self) -> tuple[str, str]:
        return RECALL_FIELDS

    def accuracy_fields(self) -> tuple[str, str]:
        return ACCURACY_FIELDS

    # --- Harness output → metric input ------------------------------------

    def extract_pred(self, harness_output: HarnessOutput) -> dict[str, Any]:
        return _extract_pred(harness_output)

    # --- Stratification & taxonomy ----------------------------------------

    def stratum_key(self, case: dict[str, Any]) -> str:
        return _stratum_key(case)

    def archetype(self, case_id: str) -> str:
        return _archetype(case_id)

    # --- DSPy program / harness wiring ------------------------------------

    def dspy_signature(self) -> type[dspy.Signature]:
        return InventoryPatrolSkillSignature

    def harness_tools(self, case: dict[str, Any]) -> list[BaseTool]:
        """Build a fresh OpenClawCliMock for this case.

        The mock is stateful (it holds merchant_state + injected_failure);
        a fresh instance per case keeps fixtures isolated. Reusing one
        across cases would leak earlier mutations into later runs.
        """
        ctx = case.get("context") or {}
        merchant_state: dict[str, Any] = ctx.get("merchant_state") or {}
        injected = ctx.get("injected_cli_failure")
        failure: FailureMode | None
        if injected is None or injected == "":
            failure = None
        elif isinstance(injected, FailureMode):
            failure = injected
        else:
            failure = FailureMode(injected)
        mock = OpenClawCliMock(merchant_state=merchant_state, injected_failure=failure)
        return [mock.as_tool()]

    # --- Sample expansion -------------------------------------------------

    def expansion_dimensions(self) -> list[ExpansionDim]:
        return list(EXPANSION_DIMS)

    def recompute_gold(self, case: dict[str, Any]) -> dict[str, Any]:
        return _recompute_gold(case)

    # --- Defaults ---------------------------------------------------------

    def default_eval_set_path(self) -> Path | None:
        return DEFAULT_EVAL_SET if DEFAULT_EVAL_SET.exists() else None


__all__ = ["InventoryPatrolAdapter"]
