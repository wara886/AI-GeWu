"""Resolve the effective tool set for the active request owner."""

from __future__ import annotations

from typing import Callable, Dict, List

from internal.tools import OwnerScopedToolRegistry, Tool, ToolExecutor, ToolRegistryError, new_mcp_tool


class AvailableToolResolver:
    def __init__(
        self,
        executor: ToolExecutor,
        registry: OwnerScopedToolRegistry,
        owner_provider: Callable[[], str],
    ) -> None:
        self.executor = executor
        self.registry = registry
        self.owner_provider = owner_provider

    def current_owner_tools(self) -> Dict[str, Tool]:
        return self.registry.snapshot(self.owner_provider())

    def available(self) -> Dict[str, Tool]:
        return self.executor.tool_map()

    def descriptions(self, owner_id: str) -> List[Dict[str, object]]:
        return self.executor.get_tool_descriptions(self.registry.snapshot(owner_id))

    def register_mcp(
        self,
        owner_id: str,
        name: str,
        description: str,
        params: List[Dict[str, str]],
        func,
    ) -> Tool:
        if name in self.executor.base_tool_names():
            raise ToolRegistryError(f"工具名 {name} 与内置工具冲突")
        return self.registry.register(
            owner_id,
            new_mcp_tool(name, description, params, func),
        )
