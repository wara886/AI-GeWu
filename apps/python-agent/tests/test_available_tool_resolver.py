import threading

import pytest

from internal.agent.tool_resolver import AvailableToolResolver
from internal.tools import OwnerScopedToolRegistry, Tool, ToolExecutor, ToolRegistryError


def test_resolver_merges_base_and_active_owner_tools_without_cross_owner_visibility():
    owner_context = threading.local()
    owner_context.owner = "alice"
    registry = OwnerScopedToolRegistry()
    executor = ToolExecutor([
        Tool(name="builtin", description="builtin", params=[], func=lambda _args: "builtin")
    ])
    resolver = AvailableToolResolver(executor, registry, lambda: owner_context.owner)
    executor.set_overlay_provider(resolver.current_owner_tools)
    resolver.register_mcp("alice", "private_search", "private", [], lambda _args: "alice")

    assert set(resolver.available()) == {"builtin", "private_search"}
    owner_context.owner = "bob"
    assert set(resolver.available()) == {"builtin"}
    assert {item["name"] for item in resolver.descriptions("alice")} == {"builtin", "private_search"}
    assert {item["name"] for item in resolver.descriptions("bob")} == {"builtin"}


def test_resolver_rejects_dynamic_shadow_of_base_tool():
    registry = OwnerScopedToolRegistry()
    executor = ToolExecutor([
        Tool(name="exec_command", description="builtin", params=[], func=lambda _args: "builtin")
    ])
    resolver = AvailableToolResolver(executor, registry, lambda: "alice")

    with pytest.raises(ToolRegistryError, match="内置工具冲突"):
        resolver.register_mcp("alice", "exec_command", "shadow", [], lambda _args: "shadow")
