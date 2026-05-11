"""DeepAgent: main entry point for the harness layer.

Assembles the LangGraph state machine, loads artifacts, and provides
a simple `run()` interface.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool

from self_deep_agents.config.models import AgentConfig, LLMConfig
from self_deep_agents.harness.graph.builder import build_graph
from self_deep_agents.harness.observability.langfuse_handler import create_langfuse_handler
from self_deep_agents.harness.prompts.manager import PromptManager
from self_deep_agents.harness.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _create_llm(config: LLMConfig) -> BaseChatModel:
    """Instantiate a LangChain chat model from config."""
    kwargs: dict[str, Any] = {
        "model": config.model,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }

    if config.provider == "openai":
        from langchain_openai import ChatOpenAI

        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOpenAI(**kwargs)

    elif config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(**kwargs)

    elif config.provider in ("dashscope", "openai_compatible"):
        from langchain_openai import ChatOpenAI

        if config.base_url:
            kwargs["base_url"] = config.base_url
        elif config.provider == "dashscope":
            kwargs["base_url"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        return ChatOpenAI(**kwargs)

    elif config.provider == "modelserver":
        from self_deep_agents.llm.modelserver_chat import ModelserverChatModel

        ms_kwargs: dict[str, Any] = {
            "model_name": config.model,
            "temperature": config.temperature,
            "max_new_tokens": config.max_tokens,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "enable_thinking": config.enable_thinking,
            "output_type": config.output_type,
            "local": config.local,
        }
        if config.config_path:
            ms_kwargs["config_path"] = config.config_path
        return ModelserverChatModel(**ms_kwargs)

    else:
        raise ValueError(f"Unsupported LLM provider: {config.provider}")


class DeepAgent:
    """Main agent class that orchestrates the LangGraph pipeline.

    Usage:
        config = load_config()
        agent = DeepAgent(config)
        result = await agent.run("Hello, what can you do?")
    """

    def __init__(
        self,
        config: AgentConfig,
        tools: list[BaseTool] | None = None,
    ) -> None:
        self._config = config
        self._tool_registry = ToolRegistry(tools)

        base_llm = _create_llm(config.llm)
        # Bind tool schemas so the model can emit tool_calls
        self._llm = (
            base_llm.bind_tools(self._tool_registry.as_list())
            if self._tool_registry.names()
            else base_llm
        )

        self._prompt_manager = PromptManager()

        # Load DSPy-optimized prompts if artifact directory exists
        prompts_dir = Path(config.artifact_dir) / "prompts"
        self._prompt_manager.load_artifacts(prompts_dir)

        # Build the graph (linear when no tools, conditional loop when tools present)
        graph_builder = build_graph(self._llm, self._prompt_manager, self._tool_registry)
        self._graph = graph_builder.compile()

        # Langfuse handler (may be None if disabled)
        self._langfuse_handler = create_langfuse_handler(config.langfuse)

        logger.info(
            "DeepAgent initialized (model=%s, provider=%s)",
            config.llm.model,
            config.llm.provider,
        )

    async def run(
        self,
        user_input: str,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Run the agent on user input and return the final response text.

        Args:
            user_input: The user's message.
            session_id: Optional session ID for trace grouping.
            metadata: Optional metadata passed to the graph state.

        Returns:
            The agent's response as a string.
        """
        session_id = session_id or str(uuid.uuid4())

        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "plan": None,
            "current_step": 0,
            "tool_results": [],
            "verification_result": None,
            "metadata": metadata or {},
        }

        invoke_config: dict[str, Any] = {}
        callbacks = []
        if self._langfuse_handler:
            callbacks.append(self._langfuse_handler)
        if callbacks:
            invoke_config["callbacks"] = callbacks

        result = await self._graph.ainvoke(initial_state, config=invoke_config)

        # Extract final response from the last AI message
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.type == "ai":
                return msg.content if isinstance(msg.content, str) else str(msg.content)

        return ""
