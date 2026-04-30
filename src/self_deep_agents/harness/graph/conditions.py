"""Conditional routing functions for the LangGraph state machine."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage

from self_deep_agents.harness.graph.state import AgentState


def should_call_tools(state: AgentState) -> Literal["tool_call", "respond"]:
    """Route plan_node output: into tool loop if tool_calls were emitted, else respond."""
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tool_call"
    return "respond"


def should_respond(state: AgentState) -> Literal["respond", "plan"]:
    """Legacy Phase 1 condition kept for backward compatibility."""
    if state.get("plan"):
        return "respond"
    return "plan"
