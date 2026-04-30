"""Minimal tool registry: holds LangChain BaseTool instances and dispatches calls.

This is the seam where mock OpenCLI (Phase D1) and real MCP tools (later) plug in.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Look up tools by name and invoke them."""

    def __init__(self, tools: list[BaseTool] | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def as_list(self) -> list[BaseTool]:
        return list(self._tools.values())

    async def ainvoke(self, name: str, arguments: dict[str, Any]) -> Any:
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"Tool not registered: {name} (known: {self.names()})")
        return await tool.ainvoke(arguments)
