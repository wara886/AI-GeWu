"""Application boundary for owner-scoped dynamic tool operations."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from internal.domain import ApplicationError
from internal.tools import ToolRegistryError
from internal.tools.tools import ToolResult


EndpointValidator = Callable[[str], str]
EndpointCaller = Callable[[str, Dict[str, Any]], ToolResult]


class ToolCatalogService:
    def __init__(
        self,
        agent: Any,
        *,
        endpoint_validator: EndpointValidator,
        endpoint_caller: EndpointCaller,
    ) -> None:
        self.agent = agent
        self.endpoint_validator = endpoint_validator
        self.endpoint_caller = endpoint_caller

    def register_mcp(
        self,
        owner_id: str,
        *,
        name: str,
        description: str,
        endpoint: str,
        params: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        owner = str(owner_id or "").strip()
        tool_name = str(name or "").strip()
        raw_endpoint = str(endpoint or "").strip()
        if not owner:
            raise ApplicationError("owner_required", "缺少工具所有者", status_code=401)
        if not tool_name or not raw_endpoint:
            raise ApplicationError("invalid_tool", "缺少 name 或 endpoint 参数", status_code=400)
        try:
            safe_endpoint = self.endpoint_validator(raw_endpoint)
        except ValueError as exc:
            raise ApplicationError("invalid_endpoint", str(exc), status_code=400) from exc

        def call_endpoint(args: Dict[str, Any]) -> ToolResult:
            return self.endpoint_caller(safe_endpoint, args)

        try:
            self.agent.register_mcp_tool(
                tool_name,
                str(description or "").strip(),
                list(params or []),
                call_endpoint,
                owner_id=owner,
            )
        except ToolRegistryError as exc:
            raise ApplicationError("tool_conflict", str(exc), status_code=409) from exc
        except ApplicationError:
            raise
        except Exception as exc:
            raise ApplicationError(
                "tool_registration_failed",
                "工具注册失败",
                status_code=500,
                retryable=False,
            ) from exc
        return {"success": True, "ok": True, "tool_name": tool_name}

    def list_tools(self, owner_id: str) -> Dict[str, Any]:
        try:
            return {"tools": self.agent.get_tools(str(owner_id or ""))}
        except Exception as exc:
            raise ApplicationError(
                "tool_catalog_unavailable",
                "工具目录暂时不可用",
                status_code=503,
                retryable=True,
            ) from exc

    def test_mcp(self, endpoint: str) -> Dict[str, Any]:
        result = self.endpoint_caller(str(endpoint or "").strip(), {})
        return {
            "success": result.success,
            "message": "连接成功" if result.success else (result.error.message if result.error else "连接失败"),
            "error_code": result.error.code if result.error else "",
            "retryable": result.error.retryable if result.error else False,
            "duration_ms": result.duration_ms,
            "metadata": result.metadata or {},
        }
