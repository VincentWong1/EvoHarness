"""Conditional routing functions for the LangGraph state machine.

Phase 1: simple linear flow (plan → respond).
Later phases add: should_use_tools, should_verify, needs_replan.
"""

from __future__ import annotations

from typing import Literal

from self_deep_agents.harness.graph.state import AgentState


def should_respond(state: AgentState) -> Literal["respond", "plan"]:
    """Decide whether to respond or re-plan.

    Phase 1: always respond after planning (no tool loop yet).
    Phase 2+ will check for tool calls and route to executor.
    """
    if state.get("plan"):
        return "respond"
    return "plan"
