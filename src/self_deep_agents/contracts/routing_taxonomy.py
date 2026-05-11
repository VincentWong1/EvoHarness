"""Routing failure taxonomy — physically separate from CLI-layer FailureMode.

Why a new enum instead of extending `FailureMode`:
- `FailureMode` is defined as the closed set of *injectable / replayable
  CLI-boundary* failures (the `_inject_failure` switch in OpenClawCliMock).
  Routing failures live one layer up — they are observable only after the
  pre-execution skill router runs, and have nothing to do with napos-cli.
- Mixing the two would force every CLI-mock branch to dispatch on members it
  cannot inject, and would muddle the F4 per-FailureMode delta.

Members are stringly-typed for the same JSONL round-trip reason as
FailureMode (see `failure_taxonomy.py` for context).
"""

from __future__ import annotations

from enum import Enum


class RoutingFailureMode(str, Enum):
    """Closed set of skill-router failures observable in eval runs."""

    WRONG_SKILL_SELECTED = "wrong_skill_selected"
    """Router picked a real skill that isn't the expected one. The agent
    then went on to do the wrong job correctly. This is what v0's wrong
    `description` is expected to trigger on adversarial queries."""

    DESCRIPTION_AMBIGUOUS = "description_ambiguous"
    """Router output indicated multiple skills tied / could not decide
    between candidates. Distinct from WRONG_SKILL_SELECTED because the
    router knows it's uncertain rather than confidently wrong."""

    NO_SKILL_MATCHED = "no_skill_matched"
    """Router declined to pick any candidate (output empty / explicit
    'none'). The agent never gets a system prompt."""


def all_routing_modes() -> frozenset[RoutingFailureMode]:
    """Return the full closed set — for coverage assertions in tests."""
    return frozenset(RoutingFailureMode)
