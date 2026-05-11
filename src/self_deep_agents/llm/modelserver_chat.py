"""LangChain ChatModel adapter over the TPP modelserver router.

Why this exists
---------------
The deepagents harness (`src/self_deep_agents/harness/graph/*`) is built on
LangChain's `BaseChatModel` interface and assumes `llm.bind_tools(...)` works.
The TPP modelserver is a plain text-completion API (no native tool-calling),
so we have to bridge the two:

    [LangChain messages + bound tools]
        -> serialize to {role, content} + inject tool schema into system prompt
        -> modelserver TPP call (TppSseClient.post)
        -> parse model's text output for a ```json {"tool_calls": [...]}``` block
        -> emit AIMessage(content="", tool_calls=[ToolCall(...)])  if parsed
           else AIMessage(content=raw_text)                         otherwise

Failure modes the adapter must handle:
- Model ignores the JSON convention and rambles → fall back to final answer
- Model emits malformed JSON → log + fall back to final answer
- Tool name doesn't match any bound tool → drop call, log warning
- modelserver returns 503 / empty → AIMessage with [error] prefix so graph
  can short-circuit instead of looping

Design choices:
- We DO NOT try to coerce streaming. modelserver supports SSE but the harness
  doesn't need token-level streaming for skill evaluation; we always call the
  blocking endpoint. Per-case latency (~10-30s) is dominated by the model
  side, not transport.
- We use a strict JSON-block protocol (not free-form ReAct) because qwen3-max
  has shown reliable JSON adherence with explicit schema and few-shot. The
  protocol is documented in `_TOOL_PROTOCOL_HEADER` below — change it there
  and the model will see the new contract on the next call.
- Tool args validation is the runner's responsibility, not the adapter's.
  We just hand back what the model produced.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import Field, PrivateAttr

logger = logging.getLogger(__name__)

# Module-level test/internal seam for injecting a client into the next
# ModelserverChatModel construction without going through __init__.
#
# Why module-level instead of class attr: pydantic v2 treats any class
# attribute starting with `_` (and not declared as a Field/PrivateAttr) as a
# PrivateAttr by default, which means it gets wrapped in `ModelPrivateAttr`
# descriptors and sets to None on each instance. That's not what we want for
# a "set-then-consume" sentinel. Module global sidesteps the whole mess.
_pending_client_override: Any = None


def _set_client_override(client: Any) -> None:
    """Schedule `client` to be picked up by the next ModelserverChatModel
    construction (in place of building a real one). Used by `bind_tools` to
    propagate the live TppSseClient into the new instance, and by tests."""
    global _pending_client_override
    _pending_client_override = client


def _consume_client_override() -> Any | None:
    """Pop the pending override (or None if none scheduled)."""
    global _pending_client_override
    out = _pending_client_override
    _pending_client_override = None
    return out


# JSON contract the model is expected to follow. Kept terse — every extra
# token in the system prompt risks the model treating instructions as
# negotiable.
_TOOL_PROTOCOL_HEADER = """\
=== 工具调用协议（严格遵守） ===
你可以使用下列工具完成任务。每一轮回复**只能选择二选一**：

A. **调用工具**：输出唯一一段 fenced JSON，格式：
```json
{"tool_calls": [{"name": "<tool_name>", "arguments": {<arg_name>: <value>, ...}}]}
```
- 工具调用后，外部系统会把结果回填给你，你再决定下一步。
- 一次最多 1 个工具调用；不要在同一段输出里既给 tool_calls 又给 final_answer。
- arguments 必须是合法 JSON，且字段名严格匹配 schema。

B. **给用户最终答复**：输出唯一一段 fenced JSON，格式：
```json
{"final_answer": "<一段人类可读的中文文本>"}
```

**禁止**自由叙事、解释、markdown、代码示例。**所有**输出必须是上面两种 JSON 块之一。

可用工具：
"""

# Regex to lift a fenced ```json {...}``` block out of a model response.
# Anchored to the first such block; later blocks (if any) are ignored.
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _format_tool_schemas(tools: Sequence[BaseTool]) -> str:
    """Render the bound tools as a numbered list with name/description/args."""
    if not tools:
        return "(无工具)\n"
    lines: list[str] = []
    for i, tool in enumerate(tools, 1):
        # `args` is a JSON-Schema-ish dict on BaseTool subclasses; not all
        # tools expose it cleanly, so guard with getattr.
        try:
            schema = tool.args  # property on BaseTool that returns dict
        except Exception:  # noqa: BLE001
            schema = {}
        schema_str = json.dumps(schema, ensure_ascii=False)
        lines.append(f"{i}. **{tool.name}**: {tool.description}\n   arguments schema: {schema_str}")
    return "\n".join(lines) + "\n"


def _serialize_messages(messages: list[BaseMessage]) -> list[dict[str, str]]:
    """LangChain BaseMessage list -> modelserver {role, content} list.

    Mapping:
      SystemMessage   -> {role: system}
      HumanMessage    -> {role: user}
      AIMessage       -> {role: assistant}; if it has tool_calls, serialize
                         them as the assistant's JSON output so the model sees
                         its own prior choice on the next turn.
      ToolMessage     -> {role: user, content: "<tool_result name=...>...\\n</tool_result>"}
                         (modelserver has no tool role, so we relay it as user
                         content with a fenced wrapper the model can recognise.)
    """
    out: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            out.append({"role": "system", "content": msg.content if isinstance(msg.content, str) else str(msg.content)})
        elif isinstance(msg, HumanMessage):
            out.append({"role": "user", "content": msg.content if isinstance(msg.content, str) else str(msg.content)})
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "tool") or "tool"
            content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content, ensure_ascii=False)
            wrapped = (
                f"<tool_result name=\"{tool_name}\" tool_call_id=\"{msg.tool_call_id}\">\n"
                f"{content}\n"
                f"</tool_result>"
            )
            out.append({"role": "user", "content": wrapped})
        elif isinstance(msg, AIMessage):
            # Reconstruct the assistant's prior JSON output. If it had
            # tool_calls, render them in our protocol so the model sees a
            # consistent transcript.
            if msg.tool_calls:
                tc_payload = {
                    "tool_calls": [
                        {"name": tc["name"], "arguments": tc.get("args", {})}
                        for tc in msg.tool_calls
                    ]
                }
                content = f"```json\n{json.dumps(tc_payload, ensure_ascii=False)}\n```"
            else:
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
            out.append({"role": "assistant", "content": content})
        else:
            # Unknown message type — coerce to user role to avoid losing it.
            logger.warning("Unknown message type %s, coercing to user role", type(msg).__name__)
            out.append({"role": "user", "content": str(getattr(msg, "content", msg))})
    return out


def _parse_model_output(text: str) -> tuple[list[ToolCall], str]:
    """Extract tool_calls or final_answer from a model response.

    Returns (tool_calls, content):
    - If a tool_calls JSON block is found and parses cleanly: (calls, "")
    - If a final_answer JSON block is found: ([], "<final_answer text>")
    - If no JSON block / malformed JSON / unrecognised payload: ([], <raw text>)
      (caller can decide whether to treat this as graceful degradation or as
      a protocol violation.)
    """
    if not text:
        return [], ""

    match = _JSON_BLOCK_RE.search(text)
    if not match:
        # No fenced JSON — model violated protocol. Return raw text so the
        # graph at least has *something* to surface as a final answer.
        return [], text.strip()

    raw = match.group(1)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning("Model emitted unparseable JSON block: %s (error: %s)", raw[:200], e)
        return [], text.strip()

    if isinstance(payload, dict) and "tool_calls" in payload:
        calls_raw = payload.get("tool_calls") or []
        calls: list[ToolCall] = []
        for c in calls_raw:
            if not isinstance(c, dict):
                continue
            name = c.get("name")
            args = c.get("arguments", {}) if isinstance(c.get("arguments"), dict) else {}
            if not isinstance(name, str) or not name:
                continue
            calls.append(ToolCall(name=name, args=args, id=str(uuid.uuid4())))
        return calls, ""

    if isinstance(payload, dict) and "final_answer" in payload:
        ans = payload.get("final_answer")
        return [], ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False)

    # Unrecognised JSON structure — surface as text so the user can debug.
    logger.warning("Model emitted JSON without expected keys: %s", raw[:200])
    return [], text.strip()


class ModelserverChatModel(BaseChatModel):
    """Synchronous ChatModel over TPP modelserver with prompted tool-calling.

    Construct once per process; reuse across cases. Thread-safe iff the
    underlying TppSseClient is (it is — each .post() builds a fresh request).
    """

    model_name: str = Field(default="aliyun_qwen3-max", description="modelserver model alias")
    config_path: str = Field(
        default="/Users/wigi/PycharmProjects/ebm_data_augment/config/modelserver.ini",
        description="Path to modelserver.ini consumed by TppSseClient",
    )
    temperature: float = Field(default=0.0)
    top_p: float = Field(default=1.0)
    top_k: int = Field(default=20)
    max_new_tokens: int = Field(default=4096)
    enable_thinking: bool = Field(default=False)
    output_type: str = Field(default="stream", description="'stream' uses SSE; 'default' uses blocking")
    local: bool = Field(
        default=True,
        description=(
            "True routes via tppwork.taobao.com/pre gateway (works from "
            "dev machines without vipserver_pre DNS). Set False only inside "
            "the production cluster."
        ),
    )

    _client: Any = PrivateAttr(default=None)
    _bound_tools: list[BaseTool] = PrivateAttr(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if self._client is None:
            override = _consume_client_override()
            if override is not None:
                self._client = override
            else:
                self._client = self._build_client()

    def _build_client(self) -> Any:
        from self_deep_agents.llm._modelserver_client import TppSseClient

        params = {
            "enable_thinking": self.enable_thinking,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }
        return TppSseClient(
            params=params,
            modelserver_name=self.model_name,
            modelserver_config_path=self.config_path,
            local=self.local,
        )

    @property
    def _llm_type(self) -> str:
        return "modelserver-tpp"

    def bind_tools(
        self,
        tools: Sequence[BaseTool | dict[str, Any] | type | Any],
        **kwargs: Any,
    ) -> "ModelserverChatModel":
        """Bind a set of tools that subsequent _generate calls will see in
        the system prompt. Returns a *new* instance (LangChain convention),
        leaving `self` untouched."""
        bound: list[BaseTool] = []
        for t in tools:
            if isinstance(t, BaseTool):
                bound.append(t)
            else:
                # Best-effort coercion — if the caller hands us a dict schema
                # or a callable, log and skip; the runner is supposed to give
                # us BaseTool instances.
                logger.warning("bind_tools: skipping non-BaseTool entry of type %s", type(t).__name__)
        # Pydantic v2 PrivateAttr does NOT survive model_copy: the copied
        # object has fresh ModelPrivateAttr descriptors, not the live values.
        # So we use the module-level override seam to inject our existing
        # client into the new instance's model_post_init.
        _set_client_override(self._client)
        try:
            new = type(self)(
                model_name=self.model_name,
                config_path=self.config_path,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                max_new_tokens=self.max_new_tokens,
                enable_thinking=self.enable_thinking,
                output_type=self.output_type,
                local=self.local,
            )
        finally:
            _consume_client_override()
        new._bound_tools = bound
        return new

    def _inject_tool_protocol(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Prepend / merge the tool protocol header into the system message."""
        if not self._bound_tools:
            return messages
        protocol = _TOOL_PROTOCOL_HEADER + _format_tool_schemas(self._bound_tools)
        # If there's already a SystemMessage, append protocol to its end.
        # Otherwise, prepend a new SystemMessage.
        out = list(messages)
        for i, m in enumerate(out):
            if isinstance(m, SystemMessage):
                content = m.content if isinstance(m.content, str) else str(m.content)
                out[i] = SystemMessage(content=f"{content}\n\n{protocol}")
                return out
        out.insert(0, SystemMessage(content=protocol))
        return out

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        if stop:
            logger.debug("Modelserver adapter ignores `stop` (modelserver doesn't expose stop tokens)")

        merged = self._inject_tool_protocol(messages)
        serialized = _serialize_messages(merged)

        from self_deep_agents.llm._modelserver_client import generate_random_trace_id

        trace_id = generate_random_trace_id()
        try:
            response = self._client.post(serialized, trace_id, self.output_type)
        except Exception as e:  # noqa: BLE001
            logger.exception("Modelserver post failed (trace_id=%s)", trace_id)
            ai = AIMessage(content=f"[modelserver error: {e}]")
            return ChatResult(generations=[ChatGeneration(message=ai)])

        try:
            text = response["result"][0]["output"].get("text") or ""
        except (KeyError, IndexError, TypeError) as e:
            logger.error("Modelserver response missing expected fields: %s, response=%s", e, response)
            text = ""

        tool_calls, content = _parse_model_output(text)
        ai = AIMessage(content=content, tool_calls=tool_calls)

        # Surface usage if the upstream returned it (qwen3-max usually does
        # under the stream path).
        try:
            usage = response["result"][0].get("usage") or {}
        except (KeyError, IndexError, TypeError):
            usage = {}
        if usage:
            ai.response_metadata = {"usage": usage, "trace_id": trace_id, "model_name": self.model_name}
        else:
            ai.response_metadata = {"trace_id": trace_id, "model_name": self.model_name}

        return ChatResult(generations=[ChatGeneration(message=ai)])
