"""StateGraph construction: wires nodes, edges, and conditional routing.

Phase 1 graph:
  START → plan → respond → END
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from self_deep_agents.harness.graph.nodes import make_plan_node, make_respond_node
from self_deep_agents.harness.graph.state import AgentState


def build_graph(
    llm: BaseChatModel,
    prompt_manager: Any,
) -> StateGraph:
    """Build and compile the agent state graph.

    Args:
        llm: The language model to use for all nodes.
        prompt_manager: Provides prompt templates for each node.

    Returns:
        A compiled LangGraph StateGraph ready for invocation.
    """
    graph = StateGraph(AgentState)

    # --- Nodes ---
    plan_node = make_plan_node(llm, prompt_manager)
    respond_node = make_respond_node(llm, prompt_manager)

    graph.add_node("plan", plan_node)
    graph.add_node("respond", respond_node)

    # --- Edges (Phase 1: linear flow) ---
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "respond")
    graph.add_edge("respond", END)

    return graph
