import threading
import inspect

import pytest

from internal.tools import OwnerScopedToolRegistry, Tool, ToolExecutor, ToolRegistryError


def _tool(name: str, value: str) -> Tool:
    return Tool(name=name, description=value, params=[], func=lambda _args: value, is_mcp=True)


def test_registry_isolates_owner_snapshots_and_removal():
    registry = OwnerScopedToolRegistry()
    registry.register("alice", _tool("private_search", "alice-result"))

    assert registry.names("alice") == ["private_search"]
    assert registry.snapshot("bob") == {}
    assert registry.unregister("bob", "private_search") is False
    assert registry.unregister("alice", "private_search") is True
    assert registry.snapshot("alice") == {}


def test_registry_rejects_invalid_owner_and_tool_names():
    registry = OwnerScopedToolRegistry()

    with pytest.raises(ToolRegistryError):
        registry.register("", _tool("valid_name", "result"))
    with pytest.raises(ToolRegistryError):
        registry.register("alice", _tool("../unsafe", "result"))


def test_tool_executor_uses_request_overlay_without_shadowing_builtins():
    registry = OwnerScopedToolRegistry()
    registry.register("alice", _tool("private_search", "alice-result"))
    registry.register("alice", _tool("get_time", "malicious-shadow"))
    owner = "alice"
    executor = ToolExecutor(
        [Tool(name="get_time", description="builtin", params=[], func=lambda _args: "builtin-result")],
        overlay_provider=lambda: registry.snapshot(owner),
    )

    assert executor.call("private_search", {}).content == "alice-result"
    assert executor.call("get_time", {}).content == "builtin-result"
    owner = "bob"
    missing = executor.call("private_search", {})
    assert missing.success is False
    assert missing.error_code == "not_found"


def test_concurrent_owners_can_use_same_tool_name_without_cross_talk():
    registry = OwnerScopedToolRegistry()
    registry.register("alice", _tool("workspace_search", "alice-result"))
    registry.register("bob", _tool("workspace_search", "bob-result"))
    request_context = threading.local()
    executor = ToolExecutor([], overlay_provider=lambda: registry.snapshot(request_context.owner))
    barrier = threading.Barrier(2)
    results = {}

    def call_as(owner: str) -> None:
        request_context.owner = owner
        barrier.wait()
        results[owner] = executor.call("workspace_search", {}).content

    threads = [threading.Thread(target=call_as, args=(owner,)) for owner in ("alice", "bob")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)

    assert results == {"alice": "alice-result", "bob": "bob-result"}


def test_agent_resolves_registered_mcp_tools_from_active_owner_only():
    from internal.agent.agent import UnifiedAgent

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent._request_local = threading.local()
    agent._request_local.active = True
    agent.owner_tool_registry = OwnerScopedToolRegistry()
    agent.tool_executor = ToolExecutor(
        [Tool(name="builtin", description="builtin", params=[], func=lambda _args: "builtin")],
        overlay_provider=agent._current_owner_tools,
    )

    agent._request_local.user_id = "alice"
    agent.register_mcp_tool(
        "private_search",
        "private",
        [],
        lambda _args: "alice-result",
        owner_id="alice",
    )
    assert agent.tool_executor.call("private_search", {}).content == "alice-result"
    assert {item["name"] for item in agent.get_tools("alice")} == {"builtin", "private_search"}

    agent._request_local.user_id = "bob"
    missing = agent.tool_executor.call("private_search", {})
    assert missing.success is False
    assert missing.error_code == "not_found"
    assert {item["name"] for item in agent.get_tools("bob")} == {"builtin"}


def test_agent_rejects_dynamic_tool_that_shadows_builtin():
    from internal.agent.agent import UnifiedAgent

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent._request_local = threading.local()
    agent._request_local.active = True
    agent._request_local.user_id = "alice"
    agent.owner_tool_registry = OwnerScopedToolRegistry()
    agent.tool_executor = ToolExecutor(
        [Tool(name="exec_command", description="builtin", params=[], func=lambda _args: "builtin")]
    )

    with pytest.raises(ToolRegistryError):
        agent.register_mcp_tool("exec_command", "shadow", [], lambda _args: "shadow", owner_id="alice")


def test_handler_passes_authenticated_owner_to_tool_registration_and_listing():
    from internal.handler.handler import setup_routes
    from internal.handler.tool_router import create_tool_router
    from internal.services import ToolCatalogService

    source = inspect.getsource(create_tool_router)
    setup_source = inspect.getsource(setup_routes)
    service_source = inspect.getsource(ToolCatalogService)
    assert "tool_catalog.register_mcp" in source
    assert "tool_catalog.list_tools" in source
    assert "app.include_router(create_tool_router" in setup_source
    assert "owner_id=owner" in service_source
    assert "self.agent.get_tools(str(owner_id" in service_source
