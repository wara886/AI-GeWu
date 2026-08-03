import asyncio

import pytest
from fastapi import HTTPException

from internal.auth import TokenError
from internal.handler.auth_router import AuthRequest, authorization_payload, create_auth_router
from internal.services import ActiveAccountRunsError


class Auth:
    def __init__(self):
        self.failure = None

    def register(self, username, _password):
        if self.failure:
            raise self.failure
        return {"success": True, "username": username}

    def login(self, username, _password):
        if self.failure:
            raise self.failure
        return {"success": True, "username": username}

    def verify_token(self, token):
        if token == "invalid":
            raise TokenError("bad token")
        return {"sub": "alice", "username": "Alice", "exp": 123}


class Lifecycle:
    def __init__(self):
        self.owners = []
        self.failure = None

    def delete_account(self, owner):
        if self.failure:
            raise self.failure
        self.owners.append(owner)


def endpoint(router, path, method):
    return next(
        route.endpoint
        for route in router.routes
        if route.path == path and method in route.methods
    )


def test_authorization_payload_rejects_missing_and_invalid_tokens():
    auth = Auth()

    with pytest.raises(HTTPException) as missing:
        authorization_payload(auth, None)
    with pytest.raises(HTTPException) as invalid:
        authorization_payload(auth, "Bearer invalid")

    assert missing.value.status_code == 401
    assert missing.value.detail["code"] == "missing_token"
    assert invalid.value.detail["code"] == "invalid_token"


def test_auth_profile_and_delete_routes_keep_contract():
    auth = Auth()
    lifecycle = Lifecycle()
    router = create_auth_router(auth, lifecycle)

    profile = asyncio.run(endpoint(router, "/api/auth/me", "GET")(
        authorization="Bearer valid",
    ))
    deleted = asyncio.run(endpoint(router, "/api/auth/me", "DELETE")(
        authorization="Bearer valid",
    ))

    assert profile == {
        "user_id": "alice",
        "username": "Alice",
        "expires_at": 123,
        "success": True,
    }
    assert deleted == {"success": True, "deleted": True}
    assert lifecycle.owners == ["alice"]


def test_delete_route_maps_active_runs_to_conflict():
    lifecycle = Lifecycle()
    lifecycle.failure = ActiveAccountRunsError("active")
    route = endpoint(create_auth_router(Auth(), lifecycle), "/api/auth/me", "DELETE")

    with pytest.raises(HTTPException) as captured:
        asyncio.run(route(authorization="Bearer valid"))

    assert captured.value.status_code == 409


def test_register_does_not_leak_unexpected_internal_error():
    auth = Auth()
    auth.failure = RuntimeError("postgres://user:secret@internal")
    route = endpoint(create_auth_router(auth, Lifecycle()), "/api/auth/register", "POST")

    with pytest.raises(HTTPException) as captured:
        asyncio.run(route(AuthRequest(username="alice", password="password123")))

    assert captured.value.status_code == 500
    assert "secret" not in str(captured.value.detail)
