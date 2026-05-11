"""Tests for ModelserverChatModel adapter.

Coverage:
- _parse_model_output: tool_calls / final_answer / no-json fallback / malformed
- _serialize_messages: System/Human/AI/Tool round-trip + AI-with-tool-calls reconstruction
- _format_tool_schemas: empty + populated
- _inject_tool_protocol: appends to existing system OR prepends new system
- bind_tools: returns new instance (LangChain convention) + _bound_tools set
- _generate: end-to-end with FakeClient — tool_calls path, final_answer path,
  modelserver error path
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from self_deep_agents.llm.modelserver_chat import (
    ModelserverChatModel,
    _consume_client_override,
    _format_tool_schemas,
    _parse_model_output,
    _serialize_messages,
    _set_client_override,
)


# ---------------------------------------------------------------------------
# Fake modelserver client (no network, no config file)
# ---------------------------------------------------------------------------


class FakeClient:
    """Records every .post call and returns a scripted response."""

    def __init__(self, response_text: str = "", *, raise_exc: Exception | None = None):
        self.response_text = response_text
        self.raise_exc = raise_exc
        self.calls: list[dict[str, Any]] = []

    def post(self, messages: list[dict[str, str]], trace_id: str, output_type: str) -> dict[str, Any]:
        self.calls.append({"messages": messages, "trace_id": trace_id, "output_type": output_type})
        if self.raise_exc:
            raise self.raise_exc
        return {
            "result": [
                {
                    "output": {"text": self.response_text, "reasoning_content": ""},
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }
            ]
        }


def _make_model(response_text: str = "", **overrides: Any) -> tuple[ModelserverChatModel, FakeClient]:
    """Construct a ModelserverChatModel with a FakeClient (no real network).

    Uses _set_client_override seam: tests set it before constructing,
    model_post_init picks it up and skips real build.
    """
    fake = FakeClient(response_text)
    _set_client_override(fake)
    try:
        model = ModelserverChatModel(
            model_name=overrides.get("model_name", "test-model"),
            config_path=overrides.get("config_path", "/dev/null"),
            temperature=overrides.get("temperature", 0.0),
            top_p=overrides.get("top_p", 1.0),
            top_k=overrides.get("top_k", 20),
            max_new_tokens=overrides.get("max_new_tokens", 4096),
            enable_thinking=overrides.get("enable_thinking", False),
            output_type=overrides.get("output_type", "stream"),
            local=overrides.get("local", False),
        )
    finally:
        _consume_client_override()  # defensive: clear if construction raised
    return model, fake


def _make_tool(name: str = "echo", description: str = "echoes input") -> StructuredTool:
    class Args(BaseModel):
        x: str = Field(description="input string")

    return StructuredTool.from_function(
        name=name,
        description=description,
        args_schema=Args,
        func=lambda x: x,
    )


# ---------------------------------------------------------------------------
# _parse_model_output
# ---------------------------------------------------------------------------


def test_parse_tool_calls_block():
    text = '```json\n{"tool_calls": [{"name": "foo", "arguments": {"x": 1}}]}\n```'
    calls, content = _parse_model_output(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "foo"
    assert calls[0]["args"] == {"x": 1}
    assert content == ""


def test_parse_final_answer_block():
    text = '```json\n{"final_answer": "done"}\n```'
    calls, content = _parse_model_output(text)
    assert calls == []
    assert content == "done"


def test_parse_no_json_falls_back_to_text():
    text = "I am rambling without any json"
    calls, content = _parse_model_output(text)
    assert calls == []
    assert content == "I am rambling without any json"


def test_parse_malformed_json_falls_back():
    text = "```json\n{not valid}\n```"
    calls, content = _parse_model_output(text)
    assert calls == []
    # When JSON is malformed, we surface the entire text (including fence)
    # as final answer for debugging.
    assert "not valid" in content


def test_parse_empty_text():
    calls, content = _parse_model_output("")
    assert calls == [] and content == ""


def test_parse_tool_calls_skips_invalid_entries():
    text = (
        '```json\n{"tool_calls": ['
        '{"name": "ok", "arguments": {"a": 1}},'  # valid
        '"not a dict",'                            # skip
        '{"arguments": {}},'                       # missing name → skip
        '{"name": "", "arguments": {}},'           # empty name → skip
        '{"name": "args_not_dict", "arguments": "oops"}'  # args coerced to {}
        ']}\n```'
    )
    calls, _ = _parse_model_output(text)
    names = [c["name"] for c in calls]
    assert names == ["ok", "args_not_dict"]
    assert calls[1]["args"] == {}


def test_parse_unrecognised_json_keys_falls_back_to_text():
    text = '```json\n{"random_key": 42}\n```'
    calls, content = _parse_model_output(text)
    assert calls == []
    assert "random_key" in content


def test_parse_picks_first_json_block_when_multiple():
    text = '```json\n{"final_answer": "first"}\n```\nthen\n```json\n{"final_answer": "second"}\n```'
    _, content = _parse_model_output(text)
    assert content == "first"


# ---------------------------------------------------------------------------
# _serialize_messages
# ---------------------------------------------------------------------------


def test_serialize_basic_roles():
    msgs = [
        SystemMessage(content="sys text"),
        HumanMessage(content="hi"),
        AIMessage(content="hello back"),
    ]
    out = _serialize_messages(msgs)
    assert out == [
        {"role": "system", "content": "sys text"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello back"},
    ]


def test_serialize_ai_with_tool_calls_reconstructs_json_block():
    ai = AIMessage(
        content="",
        tool_calls=[ToolCall(name="napos_cli", args={"command": "groups"}, id="tc1")],
    )
    out = _serialize_messages([ai])
    assert out[0]["role"] == "assistant"
    body = out[0]["content"]
    assert body.startswith("```json")
    inner = json.loads(body.split("```json")[1].split("```")[0].strip())
    assert inner == {"tool_calls": [{"name": "napos_cli", "arguments": {"command": "groups"}}]}


def test_serialize_tool_message_wraps_with_xml():
    tm = ToolMessage(content='[{"sku": "a"}]', tool_call_id="tc1", name="napos_cli")
    out = _serialize_messages([tm])
    assert out[0]["role"] == "user"
    assert 'name="napos_cli"' in out[0]["content"]
    assert 'tool_call_id="tc1"' in out[0]["content"]
    assert '[{"sku": "a"}]' in out[0]["content"]


# ---------------------------------------------------------------------------
# _format_tool_schemas
# ---------------------------------------------------------------------------


def test_format_tool_schemas_empty():
    assert _format_tool_schemas([]).strip() == "(无工具)"


def test_format_tool_schemas_lists_each_tool():
    tools = [_make_tool("alpha"), _make_tool("beta", description="beta desc")]
    rendered = _format_tool_schemas(tools)
    assert "**alpha**" in rendered
    assert "**beta**: beta desc" in rendered
    assert "arguments schema" in rendered


# ---------------------------------------------------------------------------
# _inject_tool_protocol
# ---------------------------------------------------------------------------


def test_inject_protocol_no_tools_is_noop():
    model, _ = _make_model()
    msgs = [HumanMessage(content="hi")]
    assert model._inject_tool_protocol(msgs) is msgs or model._inject_tool_protocol(msgs) == msgs


def test_inject_protocol_appends_to_existing_system():
    model, _ = _make_model()
    model._bound_tools = [_make_tool()]
    msgs = [SystemMessage(content="orig sys"), HumanMessage(content="hi")]
    out = model._inject_tool_protocol(msgs)
    assert isinstance(out[0], SystemMessage)
    assert out[0].content.startswith("orig sys")
    assert "工具调用协议" in out[0].content
    assert isinstance(out[1], HumanMessage)


def test_inject_protocol_prepends_when_no_system():
    model, _ = _make_model()
    model._bound_tools = [_make_tool()]
    msgs = [HumanMessage(content="hi")]
    out = model._inject_tool_protocol(msgs)
    assert isinstance(out[0], SystemMessage)
    assert "工具调用协议" in out[0].content
    assert isinstance(out[1], HumanMessage)


# ---------------------------------------------------------------------------
# bind_tools
# ---------------------------------------------------------------------------


def test_bind_tools_returns_new_instance_with_tools():
    model, _ = _make_model()
    tool = _make_tool()
    bound = model.bind_tools([tool])
    assert bound is not model
    assert bound._bound_tools == [tool]
    assert model._bound_tools == []  # original unchanged


def test_bind_tools_skips_non_basetool_entries():
    model, _ = _make_model()
    tool = _make_tool()
    bound = model.bind_tools([tool, {"not": "a tool"}, lambda: None])
    assert bound._bound_tools == [tool]


# ---------------------------------------------------------------------------
# _generate end-to-end
# ---------------------------------------------------------------------------


def test_generate_tool_calls_path():
    response = '```json\n{"tool_calls": [{"name": "echo", "arguments": {"x": "hi"}}]}\n```'
    model, fake = _make_model(response_text=response)
    model._bound_tools = [_make_tool("echo")]
    result = model._generate([HumanMessage(content="please call echo")])
    msg = result.generations[0].message
    assert isinstance(msg, AIMessage)
    assert msg.content == ""
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0]["name"] == "echo"
    # FakeClient saw the tool protocol injected as a system message
    sent = fake.calls[0]["messages"]
    assert sent[0]["role"] == "system"
    assert "工具调用协议" in sent[0]["content"]
    assert "**echo**" in sent[0]["content"]


def test_generate_final_answer_path():
    response = '```json\n{"final_answer": "all done"}\n```'
    model, _ = _make_model(response_text=response)
    result = model._generate([HumanMessage(content="say hi")])
    msg = result.generations[0].message
    assert msg.content == "all done"
    assert msg.tool_calls == []


def test_generate_modelserver_error_returns_error_ai_message():
    model, _ = _make_model(response_text="")
    model._client = FakeClient("", raise_exc=RuntimeError("boom"))
    result = model._generate([HumanMessage(content="anything")])
    msg = result.generations[0].message
    assert "modelserver error" in msg.content
    assert msg.tool_calls == []


def test_generate_passes_trace_id_to_client_and_sets_metadata():
    model, fake = _make_model(response_text='```json\n{"final_answer": "ok"}\n```')
    result = model._generate([HumanMessage(content="hi")])
    assert len(fake.calls) == 1
    trace_id = fake.calls[0]["trace_id"]
    assert trace_id  # non-empty UUID
    msg = result.generations[0].message
    assert msg.response_metadata["trace_id"] == trace_id
    assert msg.response_metadata["model_name"] == "test-model"
    assert msg.response_metadata["usage"]["prompt_tokens"] == 100


def test_generate_no_tools_skips_protocol_injection():
    model, fake = _make_model(response_text='```json\n{"final_answer": "ok"}\n```')
    model._generate([SystemMessage(content="orig"), HumanMessage(content="hi")])
    sys_content = fake.calls[0]["messages"][0]["content"]
    assert sys_content == "orig"  # untouched
    assert "工具调用协议" not in sys_content


def test_generate_handles_malformed_response_shape():
    """If modelserver returns an unexpected shape, we degrade gracefully."""
    fake = FakeClient("")
    fake.response_text = "ignored"
    # Override post to return a broken response
    def bad_post(messages, trace_id, output_type):
        fake.calls.append({"messages": messages, "trace_id": trace_id, "output_type": output_type})
        return {"unexpected": "shape"}
    fake.post = bad_post  # type: ignore[method-assign]
    model, _ = _make_model()
    model._client = fake
    result = model._generate([HumanMessage(content="hi")])
    # Empty text → empty content, no tool_calls. Should not raise.
    assert result.generations[0].message.content == ""
