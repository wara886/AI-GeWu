"""Owner-scoped Tool and MCP HTTP routes."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Header
from pydantic import BaseModel, Field

from internal.services import ToolCatalogService


class MCPRegisterRequest(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = ""
    endpoint: str = Field(..., min_length=1)
    params: List[Dict[str, Any]] = Field(default_factory=list)


class MCPTestRequest(BaseModel):
    endpoint: str = Field(..., min_length=1)


OwnerResolver = Callable[..., str]


def create_tool_router(
    tool_catalog: ToolCatalogService,
    resolve_owner: OwnerResolver,
) -> APIRouter:
    router = APIRouter()

    @router.post("/api/tools/mcp")
    async def register_mcp_tool(
        req: MCPRegisterRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = resolve_owner(authorization, "default_user", require_auth=True)
        return await asyncio.to_thread(
            tool_catalog.register_mcp,
            owner,
            name=req.name,
            description=req.description,
            endpoint=req.endpoint,
            params=req.params,
        )

    @router.post("/api/tools/mcp/test")
    async def test_mcp_tool(
        req: MCPTestRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        resolve_owner(authorization, "default_user", require_auth=True)
        return await asyncio.to_thread(tool_catalog.test_mcp, req.endpoint)

    @router.get("/api/tools")
    async def tools(
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = resolve_owner(authorization, user_id)
        return await asyncio.to_thread(tool_catalog.list_tools, owner)

    return router
