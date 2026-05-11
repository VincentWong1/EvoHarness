"""inventory_patrol-specific dataset extraction.

Generic load/split logic now lives in `optimizer/datasets/framework.py`.
This file owns the per-skill semantics:
- `default_eval_set_path()` → data/inventory_patrol/eval_set.synthetic.jsonl
- `archetype(case_id)` → regex over the synthetic-case naming convention
  (`syn_<archetype>_<n>` → `<archetype>`)
- `stratum_key(case)` → failure-mode-first, archetype-fallback bucketing
- `extract_inputs(case)` → pulls user_query + merchant_state from
  `case["context"]`
- `extract_gold(case)` → expected_must_have_skus, expected_inventory,
  expected_alerts, expected_skill, plus metadata (failure_modes_observed,
  case_id) for diff_skill diagnostics

The case shape comes from `data/inventory_patrol/eval_set.synthetic.md`:
    {
        "case_id": "syn_<archetype>_<n>",
        "context": {
            "user_query": <str>,
            "merchant_state": {...},
            "injected_cli_failure": <FailureMode value | null>
        },
        "expected_must_have_skus": [...],
        "expected_inventory": {...},
        "expected_alerts": [...],
        "failure_modes_observed": [...],
        "expected_skill": "inventory_patrol",
        ...
    }
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_EVAL_SET = (
    _REPO_ROOT / "data" / "inventory_patrol" / "eval_set.synthetic.jsonl"
)

_ARCHETYPE_RE = re.compile(r"^syn_(?P<name>.+?)_\d+$")


def archetype(case_id: str) -> str:
    """Extract the archetype name from a synthetic case_id.

    Example: `syn_no_required_03` → `no_required`. Returns `unknown` when
    the case_id doesn't match the synthetic naming convention (e.g. real
    trace cases captured later via Phase 2).
    """
    m = _ARCHETYPE_RE.match(case_id or "")
    return m.group("name") if m else "unknown"


def stratum_key(case: dict[str, Any]) -> str:
    """Bucket key for stratified split.

    Failure-mode-first: if `failure_modes_observed` is non-empty we stratify
    by the first observed mode (so each mode is represented proportionally
    across train/val/test). Otherwise we fall back to the archetype segment
    of `case_id`.
    """
    modes = case.get("failure_modes_observed") or []
    if modes:
        return f"failure:{modes[0]}"
    return f"archetype:{archetype(case.get('case_id', ''))}"


def extract_inputs(case: dict[str, Any]) -> dict[str, Any]:
    """Pull the prompt-input fields from the case `context` object.

    Returns the dict that maps directly onto InventoryPatrolSkillSignature's
    input fields.
    """
    ctx = case.get("context") or {}
    return {
        "user_query": ctx.get("user_query", ""),
        "merchant_state": ctx.get("merchant_state") or {},
    }


def extract_gold(case: dict[str, Any]) -> dict[str, Any]:
    """Pull the gold/expected fields from a case.

    Includes:
    - expected_must_have_skus / expected_inventory: read by framework's
      recall_metric / accuracy_metric via the adapter's recall_fields() /
      accuracy_fields() declarations.
    - expected_alerts / failure_modes_observed / case_id: used by
      diff_skill / failure-mode clusterer for diagnostics.
    - expected_skill: read by framework's routing_recall (and
      make_routing_gated_metric) when the router is wired.
    """
    return {
        "expected_must_have_skus": list(case.get("expected_must_have_skus") or []),
        "expected_inventory": dict(case.get("expected_inventory") or {}),
        "expected_alerts": list(case.get("expected_alerts") or []),
        "failure_modes_observed": list(case.get("failure_modes_observed") or []),
        "case_id": case.get("case_id", ""),
        "expected_skill": case.get("expected_skill") or "inventory_patrol",
    }


__all__ = [
    "DEFAULT_EVAL_SET",
    "archetype",
    "stratum_key",
    "extract_inputs",
    "extract_gold",
]
