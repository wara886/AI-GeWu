import asyncio

from internal.handler.tool_router import (
    MCPRegisterRequest,
    MCPTestRequest,
    create_tool_router,
)


class Catalog:
    def __init__(self):
        self.calls = []

    def register_mcp(self, owner, **payload):
        self.calls.append(("register", owner, payload))
        return {"success": True, "tool_name": payload["name"]}

    def test_mcp(self, endpoint):
        self.calls.append(("test", endpoint))
        return {"success": True}

    def list_tools(self, owner):
        self.calls.append(("list", owner))
        return {"tools": [{"name": "builtin"}]}


def endpoint(router, path, method):
    return next(
        route.endpoint
        for route in router.routes
        if route.path == path and method in route.methods
    )


def test_register_route_requires_owner_and_delegates_payload():
    catalog = Catalog()
    owner_calls = []

    def resolve_owner(authorization, fallback, *, require_auth=False):
        owner_calls.append((authorization, fallback, require_auth))
        return "alice"

    router = create_tool_router(catalog, resolve_owner)
    result = asyncio.run(endpoint(router, "/api/tools/mcp", "POST")(
        MCPRegisterRequest(
            name="private_search",
            description="Private search",
            endpoint="https://example.test/mcp",
            params=[{"name": "query", "required": True}],
        ),
        authorization="Bearer token",
    ))

    assert result == {"success": True, "tool_name": "private_search"}
    assert owner_calls == [("Bearer token", "default_user", True)]
    assert catalog.calls[0][1] == "alice"
    assert catalog.calls[0][2]["endpoint"] == "https://example.test/mcp"


def test_mcp_test_route_authenticates_before_calling_catalog():
    catalog = Catalog()
    owner_calls = []

    def resolve_owner(authorization, fallback, *, require_auth=False):
        owner_calls.append((authorization, fallback, require_auth))
        return "alice"

    router = create_tool_router(catalog, resolve_owner)
    result = asyncio.run(endpoint(router, "/api/tools/mcp/test", "POST")(
        MCPTestRequest(endpoint="https://example.test/mcp"),
        authorization="Bearer token",
    ))

    assert result == {"success": True}
    assert owner_calls == [("Bearer token", "default_user", True)]
    assert catalog.calls == [("test", "https://example.test/mcp")]


def test_tool_list_uses_resolved_owner_scope():
    catalog = Catalog()

    def resolve_owner(authorization, fallback, *, require_auth=False):
        assert authorization is None
        assert fallback == "guest-session"
        assert require_auth is False
        return "anon-owner"

    router = create_tool_router(catalog, resolve_owner)
    result = asyncio.run(endpoint(router, "/api/tools", "GET")(
        user_id="guest-session",
        authorization=None,
    ))

    assert result == {"tools": [{"name": "builtin"}]}
    assert catalog.calls == [("list", "anon-owner")]
