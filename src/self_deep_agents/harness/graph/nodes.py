"""Graph nodes for the LangGraph state machine.

Phase 1 nodes:
- plan_node: generates a plan / direct answer from user input
- respond_node: formats the final response to the user

Phase D additions:
- tool_call_node: executes tool calls emitted by plan_node and feeds
  ToolMessages back so plan_node can continue the loop.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage

from self_deep_agents.harness.graph.state import AgentState
from self_deep_agents.harness.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _get_system_message(prompt_manager: Any) -> SystemMessage:
    """Build system message from prompt manager."""
    system_text = prompt_manager.get_prompt("system")
    return SystemMessage(content=system_text)


def make_plan_node(llm: BaseChatModel, prompt_manager: Any):
    """Create the planner node.

    The planner takes user messages (plus any prior tool results threaded
    into `messages` as ToolMessages) and produces either:
      - an AIMessage with `tool_calls` (graph routes to tool_call), or
      - an AIMessage with plain content (graph routes to respond).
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


def make_tool_call_node(registry: ToolRegistry):
    """Create the tool execution node.

    Reads `tool_calls` from the most recent AIMessage, dispatches each to the
    registry, and emits one ToolMessage per call (so the LLM sees the result
    on the next plan_node turn). Also appends a structured record to
    `state.tool_results` for offline metrics (e.g. tool_call_count).

    Failures are caught and surfaced as ToolMessage(error=True) plus a
    `tool_results` entry with `error` set — the loop continues so the LLM
    can react, matching real OpenCLI behavior where errors are part of the
    failure_taxonomy the prompt must handle.
    """

    async def tool_call_node(state: AgentState) -> dict:
        messages: list[BaseMessage] = list(state["messages"])
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage):
            return {}

        tool_calls = getattr(last, "tool_calls", None) or []
        if not tool_calls:
            return {}

        new_messages: list[BaseMessage] = []
        new_results: list[dict[str, Any]] = []

        for call in tool_calls:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "")
            args = call.get("args") if isinstance(call, dict) else getattr(call, "args", {})
            call_id = (
                call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
            ) or ""

            t0 = time.perf_counter()
            error: str | None = None
            output: Any = None
            try:
                output = await registry.ainvoke(name, args or {})
            except Exception as exc:  # noqa: BLE001 — surface to LLM, don't crash graph
                error = f"{type(exc).__name__}: {exc}"
                logger.warning("tool_call failed: name=%s err=%s", name, error)
            latency_ms = int((time.perf_counter() - t0) * 1000)

            content = error if error is not None else _stringify(output)
            new_messages.append(
                ToolMessage(content=content, tool_call_id=call_id, name=name)
            )
            new_results.append(
                {
                    "call_id": call_id,
                    "tool_name": name,
                    "arguments": args or {},
                    "output": None if error else output,
                    "error": error,
                    "latency_ms": latency_ms,
                }
            )

        return {
            "messages": new_messages,
            "tool_results": list(state.get("tool_results", [])) + new_results,
            "current_step": state.get("current_step", 0) + 1,
        }

    return tool_call_node


def _stringify(output: Any) -> str:
    if isinstance(output, str):
        return output
    try:
        return json.dumps(output, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(output)


def make_respond_node(llm: BaseChatModel, prompt_manager: Any):
    """Create the responder node.

    The responder takes the plan (and tool results threaded through messages)
    and produces the final user-facing response.
    """

    async def respond_node(state: AgentState) -> dict:
        plan = state.get("plan")
        messages: list[BaseMessage] = list(state["messages"])

        # Pass-through when the last AI message is already the user-facing answer.
        # A plan of "" (empty string) is also valid — it mirrors prod traj_001/002
        # where the model legitimately replied with reply_chars=0. Only fall back
        # when plan was never set (None), which means plan_node never produced an
        # AIMessage (a wiring bug).
        last_msg = messages[-1] if messages else None
        if (
            isinstance(last_msg, AIMessage)
            and plan is not None
            and not getattr(last_msg, "tool_calls", None)
        ):
            return {}

        # Fallback: synthesize a response from plan + accumulated context
        system_msg = _get_system_message(prompt_manager)
        synthesis_prompt = SystemMessage(
            content=f"Based on this plan, provide a clear response to the user:\n\n{plan}"
        )

        llm_messages = [system_msg, synthesis_prompt] + list(messages)
        response = await llm.ainvoke(llm_messages)

        return {"messages": [response]}

    return respond_node
