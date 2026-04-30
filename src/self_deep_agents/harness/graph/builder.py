"""StateGraph construction: wires nodes, edges, and conditional routing.

When `tool_registry` is empty (Phase 1 default):
  START → plan → respond → END

When `tool_registry` has tools (Phase D):
  START → plan → (has tool_calls?) ─yes→ tool_call → plan
                                  ─no→  respond → END
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from self_deep_agents.harness.graph.conditions import should_call_tools
from self_deep_agents.harness.graph.nodes import (
    make_plan_node,
    make_respond_node,
    make_tool_call_node,
)
from self_deep_agents.harness.graph.state import AgentState
from self_deep_agents.harness.tools.registry import ToolRegistry


def build_graph(
    llm: BaseChatModel,
    prompt_manager: Any,
    tool_registry: ToolRegistry | None = None,
) -> StateGraph:
    """Build and compile the agent state graph.

    Args:
        llm: The language model to use for plan/respond nodes.
        prompt_manager: Provides prompt templates for each node.
        tool_registry: Optional ToolRegistry. If empty/None, builds the
            Phase 1 linear graph (no tool node, no conditional edge).
    """
    graph = StateGraph(AgentState)

    plan_node = make_plan_node(llm, prompt_manager)
    respond_node = make_respond_node(llm, prompt_manager)

    graph.add_node("plan", plan_node)
    graph.add_node("respond", respond_node)

    has_tools = tool_registry is not None and len(tool_registry.names()) > 0

    if has_tools:
        graph.add_node("tool_call", make_tool_call_node(tool_registry))
        graph.add_edge(START, "plan")
        graph.add_conditional_edges(
            "plan",
            should_call_tools,
            {"tool_call": "tool_call", "respond": "respond"},
        )
        graph.add_edge("tool_call", "plan")
        graph.add_edge("respond", END)
    else:
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "respond")
        graph.add_edge("respond", END)

    return graph
