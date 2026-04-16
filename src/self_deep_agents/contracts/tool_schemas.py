"""Schemas for MCP tool definitions and tool call/result structures."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ToolDefinition(BaseModel):
    """Schema for an available MCP tool."""

    name: str
    description: str
    input_schema: dict[str, Any] = {}


class ToolCall(BaseModel):
    """A request to invoke a tool."""

    tool_name: str
    arguments: dict[str, Any] = {}
    call_id: str = ""


class ToolResult(BaseModel):
    """The result of a tool invocation."""

    call_id: str = ""
    tool_name: str
    output: Any = None
    error: str | None = None
    latency_ms: int = 0
