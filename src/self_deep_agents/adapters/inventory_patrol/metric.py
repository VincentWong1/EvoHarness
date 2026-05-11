"""inventory_patrol-specific metric helpers.

The framework now owns recall/accuracy/efficiency/training arithmetic
(see `optimizer/metrics/framework.py`). This file only declares the
domain-specific field names that the adapter's `recall_fields()` /
`accuracy_fields()` return, plus the per-skill pred-allowlist used when
coercing dspy.Prediction objects into flat dicts.
"""

from __future__ import annotations


# Field-name pairs returned by InventoryPatrolAdapter.recall_fields() /
# accuracy_fields(). Pulled out as constants so tests can import them and
# re-use them without round-tripping through the adapter instance.
RECALL_FIELDS = ("expected_must_have_skus", "queried_skus")
ACCURACY_FIELDS = ("expected_inventory", "queried_inventory")


# Domain pred fields the framework should preserve when coercing
# dspy.Prediction → dict. Framework keys (tool_call_count, wall_ms,
# routed_skill, routing_failure_mode) are added by framework code; this
# list is just the inventory_patrol-specific surface.
PRED_ALLOWLIST = ("queried_skus", "queried_inventory", "alerts")


__all__ = ["RECALL_FIELDS", "ACCURACY_FIELDS", "PRED_ALLOWLIST"]
