"""Phase D graph skeleton tests: tool_call loop and Phase 1 backward compatibility."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from self_deep_agents.harness.graph.builder import build_graph
from self_deep_agents.harness.tools.registry import ToolRegistry


class _StubPromptManager:
    """Minimal PromptManager double — returns fixed strings, no Jinja loading."""

    def get_prompt(self, name: str, **_: Any) -> str:
        return {"system": "you are a test agent", "planner": ""}.get(name, "")


@tool
def echo(text: str) -> str:
    """Return the input verbatim — used to verify tool dispatch."""
    return f"echoed:{text}"


@pytest.mark.asyncio
async def test_phase1_linear_graph_when_no_tools() -> None:
    """build_graph(tools=None) keeps the original plan→respond linear shape."""
    fake_llm = GenericFakeChatModel(messages=iter([AIMessage(content="hello back")]))
    graph = build_graph(fake_llm, _StubPromptManager(), tool_registry=None).compile()

    state = {
        "messages": [HumanMessage(content="hi")],
        "plan": None,
        "current_step": 0,
        "tool_results": [],
        "verification_result": None,
        "metadata": {},
    }
    result = await graph.ainvoke(state)

    assert result["plan"] == "hello back"
    assert result["tool_results"] == []
    assert any(isinstance(m, AIMessage) and m.content == "hello back" for m in result["messages"])


@pytest.mark.asyncio
async def test_tool_loop_dispatches_then_responds() -> None:
    """plan emits tool_call → tool_call_node runs echo → plan emits final answer → respond."""
    first_turn = AIMessage(
        content="",
        tool_calls=[{"name": "echo", "args": {"text": "ping"}, "id": "call_1"}],
    )
    second_turn = AIMessage(content="done")
    fake_llm = GenericFakeChatModel(messages=iter([first_turn, second_turn]))

    registry = ToolRegistry([echo])
    graph = build_graph(fake_llm, _StubPromptManager(), tool_registry=registry).compile()

    state = {
        "messages": [HumanMessage(content="please echo ping")],
        "plan": None,
        "current_step": 0,
        "tool_results": [],
        "verification_result": None,
        "metadata": {},
    }
    result = await graph.ainvoke(state)

    # tool_results recorded exactly once with the echoed payload
    assert len(result["tool_results"]) == 1
    rec = result["tool_results"][0]
    assert rec["tool_name"] == "echo"
    assert rec["error"] is None
    assert rec["output"] == "echoed:ping"
    assert rec["call_id"] == "call_1"

    # message stream contains a ToolMessage between the two AI turns
    types = [type(m).__name__ for m in result["messages"]]
    assert "ToolMessage" in types
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.tool_call_id == "call_1"

    # final state ends on the plain AIMessage "done"
    assert result["plan"] == "done"


@pytest.mark.asyncio
async def test_tool_failure_surfaces_as_tool_message_and_continues() -> None:
    """A raising tool yields ToolMessage with the error, loop continues, no crash."""

    @tool
    def boom(x: int) -> int:
        """Always raises."""
        raise RuntimeError(f"kaboom-{x}")

    first_turn = AIMessage(
        content="",
        tool_calls=[{"name": "boom", "args": {"x": 7}, "id": "call_b"}],
    )
    second_turn = AIMessage(content="recovered")
    fake_llm = GenericFakeChatModel(messages=iter([first_turn, second_turn]))

    registry = ToolRegistry([boom])
    graph = build_graph(fake_llm, _StubPromptManager(), tool_registry=registry).compile()

    state = {
        "messages": [HumanMessage(content="trigger error")],
        "plan": None,
        "current_step": 0,
        "tool_results": [],
        "verification_result": None,
        "metadata": {},
    }
    result = await graph.ainvoke(state)

    assert len(result["tool_results"]) == 1
    rec = result["tool_results"][0]
    assert rec["error"] is not None
    assert "kaboom-7" in rec["error"]
    assert result["plan"] == "recovered"
