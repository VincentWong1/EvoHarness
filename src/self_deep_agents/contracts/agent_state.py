"""LangGraph agent state definition shared across the harness layer."""

from __future__ import annotations

from typing import Annotated, Any, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """State flowing through the LangGraph state machine.

    Each field is accessible by every graph node. The `messages` field
    uses LangGraph's `add_messages` reducer to accumulate conversation history.
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
    plan: str | None
    current_step: int
    tool_results: list[dict[str, Any]]
    verification_result: str | None
    metadata: dict[str, Any]
