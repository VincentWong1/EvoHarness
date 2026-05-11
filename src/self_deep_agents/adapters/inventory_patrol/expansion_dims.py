"""Payload-axis expansion knobs for inventory_patrol.

These declare the dimensions along which `scripts/expand_samples.py` may
perturb seed cases to widen coverage. Important boundary (per plan): only
PAYLOAD perturbations are declared here — new failure modes / new
archetypes are NOT generated synthetically; they must come from real
traces (Phase 2 work).

Mapping back to the original `scripts/synthesize_eval_set.py` design:
    merchant size           → list_length on groups[*]
    SKU/group structure     → list_length on groups[*].skus[*]
    threshold edges         → numeric_range on stock vs maxStock
    maxStock edges          → numeric_range / categorical (incl. None/0)
    CLI failures            → categorical over FailureMode names
"""

from __future__ import annotations

from self_deep_agents.contracts.failure_taxonomy import FailureMode
from self_deep_agents.optimizer.adapter import ExpansionDim


# Pool of injected_cli_failure values (canonical FailureMode str values).
# Includes empty-string sentinel for "no failure injected" so the expander
# can produce both passing and failing variants from a single seed.
_FAILURE_POOL: tuple[str, ...] = ("",) + tuple(m.value for m in FailureMode)


# Declarative knob list. Order is informational; the expander treats them
# as independent axes.
EXPANSION_DIMS: list[ExpansionDim] = [
    ExpansionDim(
        field_path="context.merchant_state.groups",
        perturber="list_length",
        range=(0, 4),
        description="number of menu groups on the merchant (covers tiny..medium shops)",
    ),
    ExpansionDim(
        field_path="context.merchant_state.groups[*].skus",
        perturber="list_length",
        range=(0, 6),
        description="SKUs per group (covers empty / single / multi-required)",
    ),
    ExpansionDim(
        field_path="context.merchant_state.groups[*].skus[*].stock",
        perturber="numeric_range",
        range=(0, 1500),
        description="stock value (covers zero, just-below-threshold, well-above)",
    ),
    ExpansionDim(
        field_path="context.merchant_state.groups[*].skus[*].maxStock",
        perturber="numeric_range",
        range=(0, 1000),
        description="maxStock cap (covers zero / normal / negative edge cases)",
    ),
    ExpansionDim(
        field_path="context.injected_cli_failure",
        perturber="categorical",
        pool=_FAILURE_POOL,
        description="napos-cli failure mode injection (empty = no failure)",
    ),
]


__all__ = ["EXPANSION_DIMS"]
