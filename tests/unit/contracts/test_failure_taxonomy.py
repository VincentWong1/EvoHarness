"""Sanity tests for the inventory_patrol failure taxonomy.

These ensure the enum stays a closed set, that string serialization round-trips
(needed for JSONL traces and DSPy Examples), and that the known_issues mapping
only points at modes that actually exist.
"""

from __future__ import annotations

from self_deep_agents.contracts.failure_taxonomy import (
    KNOWN_ISSUE_TO_MODES,
    FailureMode,
    all_modes,
)


def test_failure_mode_values_are_unique_and_lowercase() -> None:
    values = [m.value for m in FailureMode]
    assert len(values) == len(set(values)), "FailureMode values must be unique"
    assert all(v == v.lower() for v in values), "values are stored lowercase for trace round-trip"


def test_failure_mode_round_trips_through_string() -> None:
    # JSONL traces will store the .value; constructing FailureMode(value) must work.
    for mode in FailureMode:
        assert FailureMode(mode.value) is mode


def test_all_modes_returns_full_enum() -> None:
    assert all_modes() == frozenset(FailureMode)


def test_known_issue_mapping_only_references_defined_modes() -> None:
    valid = set(FailureMode)
    for issue_id, modes in KNOWN_ISSUE_TO_MODES.items():
        assert modes, f"issue {issue_id} maps to an empty mode set"
        assert modes <= valid, f"issue {issue_id} references unknown modes: {modes - valid}"


def test_known_issue_ids_match_audit_doc() -> None:
    # These are the four CLI-boundary issues from data/inventory_patrol/known_issues.md;
    # the other three (desc_mismatch, no_parallel_hint, no_output_ambiguous) are
    # intentionally not injectable failures and must NOT be in this mapping.
    expected_cli_issues = {
        "single_required_group",
        "sku_enumeration_loose",
        "maxstock_zero_div",
        "cli_error_unhandled",
    }
    assert set(KNOWN_ISSUE_TO_MODES) == expected_cli_issues


def test_every_failure_mode_is_covered_or_documented_unmapped() -> None:
    # Each mode must either be linked to ≥1 known_issue, or be in the documented
    # "unmapped" set (currently only STALE_DATA — sourced from real trace cache
    # behavior, not from a static skill.md defect).
    covered = {m for modes in KNOWN_ISSUE_TO_MODES.values() for m in modes}
    documented_unmapped = {FailureMode.STALE_DATA}
    assert covered | documented_unmapped == set(FailureMode), (
        "every FailureMode must be either covered by KNOWN_ISSUE_TO_MODES "
        "or explicitly listed as documented_unmapped in this test"
    )
