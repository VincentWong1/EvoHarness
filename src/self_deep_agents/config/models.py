"""Pydantic configuration models for selfDeepAgents."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings


class LLMConfig(BaseModel):
    """LLM provider configuration. Supports multiple providers via provider field."""

    provider: Literal[
        "openai", "anthropic", "dashscope", "openai_compatible", "modelserver"
    ] = "openai"
    model: str = "gpt-4o"
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096
    # modelserver-specific (ignored by other providers)
    config_path: str | None = None
    top_p: float = 1.0
    top_k: int = 20
    enable_thinking: bool = False
    output_type: Literal["stream", "default"] = "stream"
    # local=True 走 tppwork.taobao.com/pre gateway（开发机默认，无需 vipserver_pre DNS）；
    # 设 False 仅在生产集群内部、能解析 aigc.tpp.taobao.com.vipserver_pre 的环境用。
    # 与 ModelserverChatModel.local / TppSseClient.local 的默认值保持一致。
    local: bool = True


class MCPServerConfig(BaseModel):
    """Configuration for a single MCP server."""

    name: str
    command: str
    args: list[str] = []
    env: dict[str, str] = {}


class LangfuseConfig(BaseModel):
    """Langfuse observability configuration."""

    public_key: str = ""
    secret_key: str = ""
    host: str = "https://cloud.langfuse.com"
    project_name: str = "self-deep-agents"
    enabled: bool = True


class OptimizerConfig(BaseModel):
    """DSPy optimization pipeline configuration."""

    teacher_model: str = "gpt-4o"
    student_model: str = "gpt-4o-mini"
    mipro_candidates: int = 10
    max_bootstrapped_demos: int = 8
    max_labeled_demos: int = 4


class AgentConfig(BaseSettings):
    """Top-level configuration assembled from YAML + environment variables."""

    llm: LLMConfig = LLMConfig()
    mcp_servers: list[MCPServerConfig] = []
    langfuse: LangfuseConfig = LangfuseConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    artifact_dir: str = "artifacts"

    model_config = {"env_prefix": "SDA_", "env_nested_delimiter": "__"}
