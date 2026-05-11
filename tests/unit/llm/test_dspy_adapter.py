"""Tests for DspyChatLMAdapter (Phase E0).

Covers:
- BaseLM contract: subclass + required attrs are set by parent __init__
- forward() round-trip via messages
- forward() round-trip via prompt (no messages)
- Role mapping: system/user/human/assistant/ai → LangChain types
- Tool/function role rejection (E0 scope guard)
- usage field is dict-iterable (BaseLM._process_lm_response calls dict())
- __call__ appends to history once
- End-to-end smoke through dspy.Predict with a scripted fake LLM emitting
  the ChatAdapter-formatted [[ ## field ## ]] markers
"""

from __future__ import annotations

import dspy
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from self_deep_agents.llm.dspy_adapter import DspyChatLMAdapter, _to_lc_messages


def _fake_llm(*responses: str) -> GenericFakeChatModel:
    """One-shot helper: yield AIMessages with the given content strings."""
    return GenericFakeChatModel(messages=iter([AIMessage(content=r) for r in responses]))


# ---------- BaseLM contract ----------


def test_adapter_is_baselm_subclass() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("ok"))
    assert isinstance(adapter, dspy.BaseLM)


def test_adapter_init_populates_baselm_attrs() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("ok"), model_name="my-model", temperature=0.3, max_tokens=42)
    assert adapter.model == "my-model"
    assert adapter.model_type == "chat"
    assert adapter.cache is False  # E0 default
    assert adapter.kwargs["temperature"] == 0.3
    assert adapter.kwargs["max_tokens"] == 42
    assert adapter.history == []


def test_adapter_infers_model_name_when_not_provided() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("ok"))
    # GenericFakeChatModel has no model_name attr; falls back to type name
    assert adapter.model in {"GenericFakeChatModel", "fake-chat"}  # tolerate either inference path


# ---------- forward() shape ----------


def test_forward_messages_round_trip() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("hello world"))
    resp = adapter.forward(messages=[{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "hello world"
    assert resp.choices[0].message.tool_calls is None


def test_forward_prompt_only() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("from prompt"))
    resp = adapter.forward(prompt="hi")
    assert resp.choices[0].message.content == "from prompt"


def test_forward_requires_input() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("never"))
    with pytest.raises(ValueError):
        adapter.forward()


def test_forward_response_usage_is_dict_iterable() -> None:
    """BaseLM._process_lm_response calls dict(response.usage) — must not raise."""
    adapter = DspyChatLMAdapter(_fake_llm("x"))
    resp = adapter.forward(prompt="hi")
    as_dict = dict(resp.usage)
    assert set(as_dict.keys()) == {"prompt_tokens", "completion_tokens", "total_tokens"}


def test_forward_response_has_model_field() -> None:
    """BaseLM history entry reads response.model directly."""
    adapter = DspyChatLMAdapter(_fake_llm("x"), model_name="probe-model")
    resp = adapter.forward(prompt="hi")
    assert resp.model == "probe-model"


def test_forward_response_has_hidden_params_dict() -> None:
    """BaseLM uses getattr(response, '_hidden_params', {}).get('response_cost')."""
    adapter = DspyChatLMAdapter(_fake_llm("x"))
    resp = adapter.forward(prompt="hi")
    assert resp._hidden_params == {}
    assert resp._hidden_params.get("response_cost") is None  # no error


# ---------- role mapping ----------


def test_role_mapping_covers_system_user_assistant() -> None:
    msgs = _to_lc_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "human", "content": "h"},
            {"role": "ai", "content": "ai"},
        ]
    )
    assert isinstance(msgs[0], SystemMessage) and msgs[0].content == "sys"
    assert isinstance(msgs[1], HumanMessage)
    assert isinstance(msgs[2], AIMessage)
    assert isinstance(msgs[3], HumanMessage)
    assert isinstance(msgs[4], AIMessage)


def test_role_mapping_passes_through_to_chat_model_invoke() -> None:
    """Verify the LangChain message types reach `invoke()` unchanged.

    GenericFakeChatModel is a pydantic model with frozen field set, so we
    can't monkey-patch its `invoke` method. Wrap it in a tiny capturing
    proxy that forwards the call through.
    """

    class _CapturingProxy:
        def __init__(self, inner):
            self._inner = inner
            self.last_messages = None

        def invoke(self, messages):
            self.last_messages = list(messages)
            return self._inner.invoke(messages)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    proxy = _CapturingProxy(_fake_llm("ok"))
    adapter = DspyChatLMAdapter(proxy)  # type: ignore[arg-type]
    adapter.forward(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
        ]
    )

    assert proxy.last_messages is not None
    assert len(proxy.last_messages) == 2
    assert isinstance(proxy.last_messages[0], SystemMessage)
    assert isinstance(proxy.last_messages[1], HumanMessage)


def test_tool_role_message_raises() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("never"))
    with pytest.raises(NotImplementedError, match="tool/function role"):
        adapter.forward(messages=[{"role": "tool", "content": "ignored"}])


def test_function_role_message_raises() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("never"))
    with pytest.raises(NotImplementedError):
        adapter.forward(messages=[{"role": "function", "content": "ignored"}])


def test_unknown_role_raises_value_error() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("never"))
    with pytest.raises(ValueError, match="role"):
        adapter.forward(messages=[{"role": "nope", "content": "x"}])


# ---------- __call__ history ----------


def test_call_appends_to_history() -> None:
    adapter = DspyChatLMAdapter(_fake_llm("hello"))
    out = adapter(prompt="hi")
    # __call__ returns list of strings when only "text" key present
    assert out == ["hello"]
    assert len(adapter.history) == 1
    entry = adapter.history[0]
    for required in ("prompt", "messages", "response", "outputs", "usage", "model"):
        assert required in entry, f"missing {required} in history entry"
    assert entry["outputs"] == ["hello"]


# ---------- end-to-end via dspy.Predict ----------


class _TinySig(dspy.Signature):
    """Given the fields `q`, produce the fields `a`."""

    q: str = dspy.InputField()
    a: str = dspy.OutputField()


def test_dspy_predict_smoke_round_trip() -> None:
    """Load-bearing test: dspy.Predict with our adapter must parse the
    ChatAdapter-formatted text back into typed outputs.

    The fake LLM emits a single AIMessage matching dspy's expected format:
        [[ ## a ## ]]
        42
        [[ ## completed ## ]]

    If this passes, MIPROv2's per-candidate dspy.Predict calls will work
    too (modulo real-LLM format adherence, which is an E3-runtime concern).
    """
    fake_response = "[[ ## a ## ]]\n42\n[[ ## completed ## ]]\n"
    adapter = DspyChatLMAdapter(_fake_llm(fake_response))

    # dspy.context isolates the configure scope from other tests
    with dspy.context(lm=adapter):
        result = dspy.Predict(_TinySig)(q="anything")

    assert result.a == "42"
