"""LLM provider adapters for selfDeepAgents.

Currently exposes:
- `ModelserverChatModel`: LangChain BaseChatModel adapter over the TPP
  modelserver router (text-completion API only — tool-calling is implemented
  via prompted JSON contract, not native tool_use).
- `DspyChatLMAdapter`: DSPy BaseLM subclass wrapping a LangChain
  BaseChatModel, so MIPROv2 / dspy.Predict / dspy.Module call through the
  same upstream LLM the harness uses.
"""
from self_deep_agents.llm.dspy_adapter import DspyChatLMAdapter
from self_deep_agents.llm.modelserver_chat import ModelserverChatModel

__all__ = ["DspyChatLMAdapter", "ModelserverChatModel"]
