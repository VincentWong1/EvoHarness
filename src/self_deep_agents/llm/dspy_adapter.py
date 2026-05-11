"""DSPy ↔ LangChain BaseChatModel adapter (Phase E0).

Why this exists
---------------
The architecture splits LLM use into two layers:

    Harness layer (DeepAgents/LangGraph)  ──┐
                                            ├── ONE BaseChatModel instance
    Optimization layer (DSPy MIPROv2 etc.) ─┘

Phase E uses MIPROv2 to auto-optimize SKILL.md. MIPROv2 evaluates each
candidate prompt by calling `dspy.Predict` under `dspy.configure(lm=...)`.
For the diff "MIPROv2-optimized vs v0.5 baseline" to mean anything, BOTH
runs must hit the same upstream LLM (modelserver glm-5.1 in the current
campaign). This adapter is what makes the existing LangChain BaseChatModel
returned by `_create_llm()` usable as a `dspy.LM`.

What it covers
--------------
- `forward(prompt=None, messages=None, **kwargs)` — sync. Maps DSPy's
  message dicts to LangChain message types, calls `chat_model.invoke`,
  returns an OpenAI-shaped response object that DSPy's `_process_lm_response`
  reads (`.choices[i].message.content`, `dict(.usage)`, `.model`,
  `getattr(., "_hidden_params", {})`).

What it does NOT cover (intentionally — Phase E0 scope)
-------------------------------------------------------
- Async (`aforward`) — MIPROv2 sync path is enough for our 55-case eval.
- Tool calls inside the dspy.Module — InventoryPatrolSkillProgram does
  not emit tool calls; tool execution stays in the LangGraph nodes.
  `role="tool"` messages raise `NotImplementedError` so a future regression
  fails loudly.
- Streaming, retries, cost accounting — handled upstream / not needed.

Cache: `cache=False` by default for E0; E3's `dspy.configure(cache=True)`
is what flips it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import dspy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


_ROLE_TO_LC = {
    "system": SystemMessage,
    "user": HumanMessage,
    "human": HumanMessage,
    "assistant": AIMessage,
    "ai": AIMessage,
}


def _infer_model_name(chat_model: BaseChatModel) -> str:
    """Best-effort label for `self.model` — used by dspy.history rows.

    Not load-bearing: dspy itself doesn't dispatch on this string when the
    LM is custom (no litellm lookup happens in our forward). Just needs to
    be a stable, descriptive identifier for log inspection.
    """
    for attr in ("model_name", "model", "model_id"):
        v = getattr(chat_model, attr, None)
        if isinstance(v, str) and v:
            return v
    return type(chat_model).__name__


def _to_lc_messages(messages: list[dict[str, Any]]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if role == "tool" or role == "function":
            raise NotImplementedError(
                "DspyChatLMAdapter (E0) does not handle tool/function role "
                "messages — tool execution lives in the LangGraph harness, "
                "not inside dspy.Module. If MIPROv2 is emitting tool roles, "
                "the program signature has drifted out of E0 scope."
            )
        cls = _ROLE_TO_LC.get(role)
        if cls is None:
            raise ValueError(f"Unsupported message role for dspy adapter: {role!r}")
        out.append(cls(content=content if isinstance(content, str) else str(content)))
    return out


def _wrap_openai_shape(text: str, *, model: str) -> SimpleNamespace:
    """Build the minimum OpenAI-shaped response that dspy.BaseLM expects.

    Reading `.venv/.../dspy/clients/base_lm.py:51-88` shows the access
    pattern: `response.choices[i].message.content`, `dict(response.usage)`,
    `response.model`, `getattr(response, "_hidden_params", {}).get(...)`.
    A nested SimpleNamespace satisfies all of these except `usage`, which
    needs to be dict-iterable — use a plain dict for that field.
    """
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=None),
            )
        ],
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        model=model,
        _hidden_params={},
    )


class DspyChatLMAdapter(dspy.BaseLM):
    """Wraps a LangChain `BaseChatModel` so DSPy can call it.

    Usage:
        from self_deep_agents.harness.agent import _create_llm
        from self_deep_agents.config.models import AgentConfig

        llm = _create_llm(AgentConfig().llm)
        dspy.configure(lm=DspyChatLMAdapter(llm))
        # ... now dspy.Predict / dspy.Module / MIPROv2 routes through `llm`

    Intentionally wraps the *raw* chat model — NOT a `bind_tools(...)` wrap.
    The dspy program is the optimization surface; tool calling lives in the
    LangGraph harness.
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        model_name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1000,
        cache: bool = False,
    ) -> None:
        super().__init__(
            model=model_name or _infer_model_name(chat_model),
            model_type="chat",
            temperature=temperature,
            max_tokens=max_tokens,
            cache=cache,
        )
        self._chat_model = chat_model

    def forward(
        self,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        if messages:
            lc_messages = _to_lc_messages(messages)
        elif prompt is not None:
            lc_messages = [HumanMessage(content=str(prompt))]
        else:
            raise ValueError("DspyChatLMAdapter.forward requires `prompt` or `messages`.")

        ai_msg = self._chat_model.invoke(lc_messages)
        text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        return _wrap_openai_shape(text, model=self.model)


__all__ = ["DspyChatLMAdapter"]
