"""Failure taxonomy shared by harness mock (D1) and metrics (Phase C).

Defines the closed set of failure modes that can occur at the OpenCLI/data-source
boundary for the `inventory_patrol` skill. The mock CLI samples failures from
this set according to the empirical frequency in real traces; metrics use the
same set when attributing per-case failures in Phase F's diff report.

Non-CLI issues (router miss, prompt ambiguity, missing parallel hint) are
tracked in `data/inventory_patrol/known_issues.md` under `category` but are
*not* in this enum — they are not injectable failures, they are skill-content
defects observable only by running the skill end-to-end.
"""

from __future__ import annotations

from enum import Enum


class FailureMode(str, Enum):
    """Closed set of injectable / replayable CLI-boundary failures.

    Members are also strings so they round-trip cleanly through JSONL traces
    and DSPy `Example` payloads without explicit serialization.
    """

    TIMEOUT = "timeout"
    """CLI never returned within the wall-clock budget."""

    PARTIAL_RESULT = "partial_result"
    """Response is well-formed but missing entries the prompt expected
    (e.g. only one of N REQUIRED groups returned)."""

    STALE_DATA = "stale_data"
    """Response references a snapshot older than the case timestamp; same
    SKU may show inconsistent stock across calls in the same run."""

    MALFORMED_RESPONSE = "malformed_response"
    """Non-JSON, schema-violating, or numerically nonsensical payload
    (includes maxStock = 0 / null / negative)."""

    SKU_MISMATCH = "sku_mismatch"
    """SKU list returned does not match the canonical REQUIRED-group SKU
    list for that merchant (drops, dupes, or alien SKUs)."""

    UNAUTHORIZED = "unauthorized"
    """401 / permission-denied from the CLI; no payload at all."""


# Maps known_issues.md issue_id → FailureMode subset that the issue surfaces.
# Issues whose category is non-CLI (ROUTING / LATENCY / PROMPT_AMBIGUITY) are
# intentionally absent — they are not failure-mode-injectable.
KNOWN_ISSUE_TO_MODES: dict[str, frozenset[FailureMode]] = {
    "single_required_group": frozenset({FailureMode.PARTIAL_RESULT}),
    "sku_enumeration_loose": frozenset({FailureMode.SKU_MISMATCH}),
    "maxstock_zero_div": frozenset({FailureMode.MALFORMED_RESPONSE}),
    "cli_error_unhandled": frozenset(
        {
            FailureMode.TIMEOUT,
            FailureMode.UNAUTHORIZED,
            FailureMode.MALFORMED_RESPONSE,
        }
    ),
}


def all_modes() -> frozenset[FailureMode]:
    """Return the full closed set — useful for mock fidelity coverage checks."""
    return frozenset(FailureMode)
