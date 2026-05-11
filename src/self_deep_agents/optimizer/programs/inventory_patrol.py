"""DSPy programs for inventory_patrol — one Signature per SKILL.md sub-step.

Per progress doc Phase E2: we split the monolithic SKILL.md into three
independently optimizable Signatures so BootstrapFewShotWithRandomSearch can
diagnose which sub-step is losing recall/accuracy rather than blaming the
whole prompt.

Signature boundaries follow the three SKILL.md steps that have known_issues:
    Step 2 (select REQUIRED groups)     → SelectRequiredGroups    (issues #1, #2)
    Step 3-4 (enumerate + parse SKUs)   → EnumerateGroupSkus      (issues #3, #6)
    Step 5 (decide stock alerts)        → StockAlertDecision      (issue #4)

Non-goals for this module:
- Actually running the Signatures end-to-end (E6 will wire them in a Module).
- Replacing the LangGraph runner path (the runner stays the ground-truth
  execution for the `pred` → metric link; Signatures are the *optimization*
  surface, not the *execution* surface).

The InventoryPatrolProgram composite is included as a thin dspy.Module
wrapper for eventual end-to-end evaluation. It is NOT plumbed into Phase
D2.3's runner — that happens in E6.
"""

from __future__ import annotations

from typing import Any

import dspy


# ---------- Signatures ----------


class SelectRequiredGroups(dspy.Signature):
    """Given the flat list of a merchant's menu groups, return the
    `groupGlobalId`s of all groups with `categoryMode == "REQUIRED"`.

    Behavior requirements (from data/inventory_patrol/known_issues.md):
    - Must handle ZERO, ONE, and MULTIPLE REQUIRED groups uniformly
      (issue #2: v0 prompt wrongly assumed single group → recall miss
      whenever a merchant had multi-group setups).
    - Must NOT emit a REQUIRED group if none exists (issue #1: wrong
      description would route off-topic queries in; this Signature must
      still cleanly say "nothing to do" when categoryMode values are all
      NORMAL).
    - `reasoning` is a brief explanation so BootstrapFewShot demos are
      more informative than bare id lists.
    """

    groups: list[dict] = dspy.InputField(
        desc=(
            "All menu groups for this merchant. Each entry has at least "
            "{groupGlobalId, categoryName, categoryMode}. categoryMode is "
            "one of REQUIRED / NORMAL (possibly others)."
        )
    )
    required_group_ids: list[str] = dspy.OutputField(
        desc=(
            "List of groupGlobalId strings for every group where "
            "categoryMode == 'REQUIRED'. Empty list if none exist."
        )
    )
    reasoning: str = dspy.OutputField(
        desc="One-sentence justification: which groups were selected and why."
    )


class EnumerateGroupSkus(dspy.Signature):
    """Given a single REQUIRED group's raw `napos-cli shop-commodity group list`
    response, enumerate ALL SKUs with their stock / maxStock values.

    Behavior requirements (from known_issues.md):
    - Must enumerate EVERY SKU in the response array — no sampling, no
      de-duplication unless upstream duplicates (issue #3: v0 prompt did
      not force full enumeration → recall miss).
    - Must preserve the raw `stock` and `maxStock` values as emitted,
      including `null`, missing-field, or non-int shapes. Downstream
      Signature (StockAlertDecision) decides what's valid.
    - If the raw response is malformed (non-JSON, truncated, HTML error
      page — FailureMode.MALFORMED_RESPONSE from failure_taxonomy), emit
      an empty SKU list and record the reason in `extraction_notes`.
      NEVER fabricate SKUs to cover up a failure (issue #6).
    """

    group_id: str = dspy.InputField(desc="The groupGlobalId being listed.")
    raw_list_response: str = dspy.InputField(
        desc=(
            "Raw stdout from `napos-cli shop-commodity group list --group-id "
            "<id> --json`. Typically a JSON array of SKU entries, but may be "
            "truncated / non-JSON when the upstream CLI failed."
        )
    )
    skus: list[str] = dspy.OutputField(
        desc="Ordered list of skuName strings in this group. Empty if parsing failed."
    )
    stock_by_sku: dict[str, Any] = dspy.OutputField(
        desc=(
            "Mapping skuName → stock as seen in the raw response. "
            "May be null or missing per SKU."
        )
    )
    max_stock_by_sku: dict[str, Any] = dspy.OutputField(
        desc=(
            "Mapping skuName → maxStock as seen in the raw response. "
            "May be null / 0 / negative / missing per SKU."
        )
    )
    extraction_notes: str = dspy.OutputField(
        desc=(
            "Empty string on clean parse; otherwise a one-line diagnostic "
            "(e.g. 'truncated JSON at offset N', 'HTML error page returned')."
        )
    )


class StockAlertDecision(dspy.Signature):
    """Given a REQUIRED group's SKUs + stock/maxStock, decide which SKUs need
    a stock alert (stock < maxStock × 10%) and which must be skipped due to
    invalid maxStock semantics.

    Behavior requirements (from known_issues.md issue #4 / FailureMode.
    MALFORMED_RESPONSE):
    - Alert when `stock < maxStock * 0.10` AND both values are valid numbers
      AND maxStock > 0.
    - SKIP the SKU (neither alert nor error) when:
        * maxStock is None / missing / 0 / negative / non-numeric, OR
        * stock is None / missing / non-numeric.
      Each skipped SKU MUST appear in `skipped_skus_with_reason` with a
      short reason — silently dropping SKUs hides the root cause of prod's
      "查数结果无效" complaints.
    - Alerts are returned as objects to support Phase F's diff against
      `expected_alerts` in eval_set.jsonl.
    """

    skus: list[str] = dspy.InputField(desc="All SKU names in this REQUIRED group.")
    stock_by_sku: dict[str, Any] = dspy.InputField(
        desc="Mapping skuName → stock (may be null / missing)."
    )
    max_stock_by_sku: dict[str, Any] = dspy.InputField(
        desc="Mapping skuName → maxStock (may be null / 0 / negative / missing)."
    )
    alerts: list[dict] = dspy.OutputField(
        desc=(
            "List of alert objects [{skuName, stock, maxStock}] for every SKU "
            "where stock < maxStock × 10% and both values are valid."
        )
    )
    skipped_skus_with_reason: list[dict] = dspy.OutputField(
        desc=(
            "List of [{skuName, reason}] for every SKU that was neither "
            "alerted nor cleared, e.g. maxStock=0, maxStock=null, stock=null."
        )
    )


# ---------- Composite Module (for E6 end-to-end optimization) ----------


class InventoryPatrolProgram(dspy.Module):
    """Thin composition: select → enumerate → decide, chained.

    This is NOT what the runner uses today — runner calls the LangGraph harness
    with the raw SKILL.md. This Module exists so E6's BootstrapFewShotWithRandomSearch
    has a callable program to optimize sub-step-by-sub-step:

        program = InventoryPatrolProgram()
        optimized = BootstrapFewShotWithRandomSearch(metric=...).compile(program, trainset=...)

    The `forward` method takes a full menu snapshot + a dict mapping
    group_id → raw_list_response (what a real run's tool_call_trace would
    feed in). It returns a dict matching the shape our metrics expect.
    """

    def __init__(self) -> None:
        super().__init__()
        self.select = dspy.Predict(SelectRequiredGroups)
        self.enumerate = dspy.Predict(EnumerateGroupSkus)
        self.decide = dspy.Predict(StockAlertDecision)

    def forward(
        self,
        groups: list[dict],
        list_responses: dict[str, str],
    ) -> dspy.Prediction:
        sel = self.select(groups=groups)
        all_skus: list[str] = []
        stock_by_sku: dict[str, Any] = {}
        max_stock_by_sku: dict[str, Any] = {}
        per_group_notes: dict[str, str] = {}

        for gid in sel.required_group_ids:
            raw = list_responses.get(gid, "")
            enum = self.enumerate(group_id=gid, raw_list_response=raw)
            for name in enum.skus:
                if name not in all_skus:
                    all_skus.append(name)
            stock_by_sku.update(enum.stock_by_sku or {})
            max_stock_by_sku.update(enum.max_stock_by_sku or {})
            if enum.extraction_notes:
                per_group_notes[gid] = enum.extraction_notes

        if all_skus:
            dec = self.decide(
                skus=all_skus,
                stock_by_sku=stock_by_sku,
                max_stock_by_sku=max_stock_by_sku,
            )
            alerts = dec.alerts
            skipped = dec.skipped_skus_with_reason
        else:
            alerts = []
            skipped = []

        return dspy.Prediction(
            required_group_ids=list(sel.required_group_ids),
            queried_skus=all_skus,
            stock_by_sku=stock_by_sku,
            max_stock_by_sku=max_stock_by_sku,
            alerts=alerts,
            skipped_skus_with_reason=skipped,
            per_group_notes=per_group_notes,
            select_reasoning=sel.reasoning,
        )


__all__ = [
    "SelectRequiredGroups",
    "EnumerateGroupSkus",
    "StockAlertDecision",
    "InventoryPatrolProgram",
]
