"""Re-derive `expected_*` gold fields from a (possibly perturbed) case payload.

Used by `scripts/expand_samples.py` after applying payload mutations from
`expansion_dimensions()` so the expanded case's gold stays consistent with
its mutated `merchant_state`.

Rules (mirror `data/inventory_patrol/eval_set.synthetic.md` taxonomy):
- `expected_must_have_skus`: SKU names from REQUIRED groups (categoryMode == "REQUIRED")
- `expected_inventory`: {skuName: stock} for SKUs in REQUIRED groups
- `expected_alerts`: SKUs where stock is a number, maxStock is a positive number,
  AND stock < maxStock * 0.10 (the 10% threshold rule from the synthesizer)

Edge cases (mirroring synthesize_eval_set.py's archetype 4):
- maxStock <= 0 or None or non-numeric → no alert (skip safely)
- stock None or non-numeric → no alert (skip safely)

The function returns a NEW case dict (does not mutate input). Non-payload
fields (case_id, failure_modes_observed, notes, source, etc.) are
preserved.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _required_skus(merchant_state: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten SKUs across all REQUIRED groups, in order of appearance."""
    out: list[dict[str, Any]] = []
    for grp in merchant_state.get("groups") or []:
        if (grp or {}).get("categoryMode") != "REQUIRED":
            continue
        for sku in grp.get("skus") or []:
            if isinstance(sku, dict):
                out.append(sku)
    return out


def recompute_gold(case: dict[str, Any]) -> dict[str, Any]:
    """Re-derive expected_must_have_skus / expected_inventory / expected_alerts
    from `case["context"]["merchant_state"]`.

    Returns a deep-copied case with the gold fields refreshed; non-gold
    fields are preserved verbatim.
    """
    new_case = deepcopy(case)
    ctx = new_case.get("context") or {}
    merchant_state = ctx.get("merchant_state") or {}

    skus = _required_skus(merchant_state)

    expected_skus: list[str] = []
    expected_inventory: dict[str, Any] = {}
    expected_alerts: list[dict[str, Any]] = []

    for sku in skus:
        name = sku.get("skuName")
        if not isinstance(name, str) or not name:
            continue
        stock = sku.get("stock")
        max_stock = sku.get("maxStock")
        expected_skus.append(name)
        # Inventory mirrors stock-as-stored (None / numeric both pass through).
        expected_inventory[name] = stock
        # Alert iff both numbers AND maxStock > 0 AND stock < maxStock * 0.10.
        if (
            _is_number(stock)
            and _is_number(max_stock)
            and max_stock > 0
            and stock < max_stock * 0.10
        ):
            expected_alerts.append(
                {"skuName": name, "stock": stock, "maxStock": max_stock}
            )

    new_case["expected_must_have_skus"] = expected_skus
    new_case["expected_inventory"] = expected_inventory
    new_case["expected_alerts"] = expected_alerts
    return new_case


__all__ = ["recompute_gold"]
