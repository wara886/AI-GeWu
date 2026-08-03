import inspect

import pytest

from internal.domain import ApplicationError
from internal.services import ToolCatalogService
from internal.tools import ToolRegistryError
from internal.tools.tools import ToolResult


class FakeAgent:
    def __init__(self):
        self.registrations = []
        self.tools_by_owner = {}
        self.failure = None

    def register_mcp_tool(self, name, description, params, func, *, owner_id):
        if self.failure:
            raise self.failure
        self.registrations.append((name, description, params, func, owner_id))
        self.tools_by_owner.setdefault(owner_id, []).append({"name": name, "is_mcp": True})

    def get_tools(self, owner_id):
        if self.failure:
            raise self.failure
        return [{"name": "builtin", "is_mcp": False}, *self.tools_by_owner.get(owner_id, [])]


def service(agent=None, caller=None, validator=None):
    return ToolCatalogService(
        agent or FakeAgent(),
        endpoint_validator=validator or (lambda endpoint: endpoint),
        endpoint_caller=caller or (lambda _endpoint, _args: ToolResult(success=True, payload="ok")),
    )


def test_application_error_envelope_has_stable_public_fields():
    error = ApplicationError(
        "tool_conflict",
        "工具名冲突",
        status_code=409,
        details={"tool_name": "search"},
    )

    assert error.status_code == 409
    assert error.envelope("request-12345678").to_dict() == {
        "code": "tool_conflict",
        "message": "工具名冲突",
        "retryable": False,
        "request_id": "request-12345678",
        "details": {"tool_name": "search"},
    }


def test_tool_catalog_registers_validated_endpoint_for_authenticated_owner():
    agent = FakeAgent()
    calls = []
    catalog = service(
        agent,
        validator=lambda _endpoint: "https://safe.example.test/run",
        caller=lambda endpoint, args: calls.append((endpoint, args)) or ToolResult(success=True, payload="done"),
    )

    response = catalog.register_mcp(
        "alice",
        name="private_search",
        description="private",
        endpoint="https://input.example.test/run",
        params=[{"name": "query", "type": "string"}],
    )
    registered = agent.registrations[0]
    result = registered[3]({"query": "hello"})

    assert response["tool_name"] == "private_search"
    assert registered[4] == "alice"
    assert result.payload == "done"
    assert calls == [("https://safe.example.test/run", {"query": "hello"})]
    assert [item["name"] for item in catalog.list_tools("alice")["tools"]] == ["builtin", "private_search"]
    assert [item["name"] for item in catalog.list_tools("bob")["tools"]] == ["builtin"]


def test_tool_catalog_maps_validation_and_conflicts_without_leaking_internal_errors():
    invalid = service(validator=lambda _endpoint: (_ for _ in ()).throw(ValueError("blocked endpoint")))
    with pytest.raises(ApplicationError) as invalid_error:
        invalid.register_mcp("alice", name="tool", description="", endpoint="http://local", params=[])
    assert invalid_error.value.code == "invalid_endpoint"
    assert invalid_error.value.status_code == 400

    agent = FakeAgent()
    agent.failure = ToolRegistryError("already exists")
    with pytest.raises(ApplicationError) as conflict_error:
        service(agent).register_mcp(
            "alice", name="tool", description="", endpoint="https://example.test", params=[]
        )
    assert conflict_error.value.code == "tool_conflict"
    assert conflict_error.value.status_code == 409

    agent.failure = RuntimeError("postgres://user:secret@internal/tool-registry")
    with pytest.raises(ApplicationError) as internal_error:
        service(agent).register_mcp(
            "alice", name="tool", description="", endpoint="https://example.test", params=[]
        )
    assert internal_error.value.code == "tool_registration_failed"
    assert "secret" not in internal_error.value.message


def test_handler_tool_routes_delegate_to_application_service():
    from internal.handler.handler import setup_routes
    from internal.handler.tool_router import create_tool_router

    source = inspect.getsource(create_tool_router)
    setup_source = inspect.getsource(setup_routes)
    assert "tool_catalog.register_mcp" in source
    assert "tool_catalog.test_mcp" in source
    assert "tool_catalog.list_tools" in source
    assert "@app.exception_handler(ApplicationError)" in setup_source
