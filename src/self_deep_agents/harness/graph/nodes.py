"""Graph nodes for the LangGraph state machine.

Phase 1 provides two nodes:
- plan_node: generates a plan / direct answer from user input
- respond_node: formats the final response to the user
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

from self_deep_agents.harness.graph.state import AgentState


def _get_system_message(prompt_manager: Any) -> SystemMessage:
    """Build system message from prompt manager."""
    system_text = prompt_manager.get_prompt("system")
    return SystemMessage(content=system_text)


def make_plan_node(llm: BaseChatModel, prompt_manager: Any):
    """Create the planner node.

    The planner takes user messages and produces a plan or direct answer.
    In Phase 1 (no tools), it simply generates a response.
    """

    async def plan_node(state: AgentState) -> dict:
        messages: list[BaseMessage] = list(state["messages"])

        system_msg = _get_system_message(prompt_manager)
        planner_instruction = prompt_manager.get_prompt("planner")

        llm_messages = [system_msg]
        if planner_instruction:
            llm_messages.append(SystemMessage(content=planner_instruction))
        llm_messages.extend(messages)

        response = await llm.ainvoke(llm_messages)

        plan_text = response.content if isinstance(response.content, str) else str(response.content)

        return {
            "messages": [response],
            "plan": plan_text,
            "current_step": state.get("current_step", 0) + 1,
        }

    return plan_node


def make_respond_node(llm: BaseChatModel, prompt_manager: Any):
    """Create the responder node.

    The responder takes the plan (and in later phases, tool results / verification)
    and produces the final user-facing response.
    """

    async def respond_node(state: AgentState) -> dict:
        plan = state.get("plan")
        messages: list[BaseMessage] = list(state["messages"])

        # In Phase 1, the plan IS the response — no tools or verification yet.
        # If the last message is already the AI plan response, just pass through.
        last_msg = messages[-1] if messages else None
        if isinstance(last_msg, AIMessage) and plan:
            return {}

        # Fallback: ask LLM to synthesize a response from plan + context
        system_msg = _get_system_message(prompt_manager)
        synthesis_prompt = SystemMessage(
            content=f"Based on this plan, provide a clear response to the user:\n\n{plan}"
        )

        llm_messages = [system_msg, synthesis_prompt] + list(messages)
        response = await llm.ainvoke(llm_messages)

        return {"messages": [response]}

    return respond_node
