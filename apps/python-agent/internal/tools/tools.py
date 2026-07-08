# tools — 工具定义与调用（time / weather / search）
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import requests
from internal.sandbox import ExecResult, exec_command_sandbox

logger = logging.getLogger(__name__)


@dataclass
class Tool:
    name: str
    description: str
    params: List[Dict[str, str]]
    func: Callable
    is_mcp: bool = False


@dataclass
class CallResult:
    success: bool
    content: str
    error: Optional[str] = None
    duration_ms: int = 0
    error_code: str = ""
    retryable: bool = False
    metadata: Optional[Dict[str, str]] = None


@dataclass
class ToolError:
    code: str
    message: str
    retryable: bool = False


@dataclass
class ToolResult:
    success: bool
    payload: str = ""
    payload_json: Optional[Dict[str, Any]] = None
    error: Optional[ToolError] = None
    duration_ms: int = 0
    metadata: Optional[Dict[str, str]] = None

    def to_call_result(self) -> CallResult:
        return CallResult(
            success=self.success,
            content=self.payload,
            error=self.error.message if self.error else None,
            duration_ms=self.duration_ms,
            error_code=self.error.code if self.error else "",
            retryable=self.error.retryable if self.error else False,
            metadata=self.metadata,
        )


# ─────────────────────────────── 内置工具 ────────────────────────────────

def get_time(_args: Dict[str, str]) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def get_weather(args: Dict[str, str], _cfg: Optional[Any] = None) -> str:
    city = args.get("city", "北京")
    try:
        resp = requests.get(
            f"https://wttr.in/{city}",
            params={"format": "j1", "lang": "zh"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        current = (data.get("current_condition") or [{}])[0]
        weather = (current.get("lang_zh") or current.get("weatherDesc") or [{}])[0].get("value", "")
        temp = current.get("temp_C", "")
        feels_like = current.get("FeelsLikeC", "")
        humidity = current.get("humidity", "")
        wind = current.get("windspeedKmph", "")
        observed_at = current.get("localObsDateTime", "")
        return (
            f"{city} 实时天气：{weather or '未知'}，气温 {temp}°C，体感 {feels_like}°C，"
            f"湿度 {humidity}%，风速 {wind} km/h。观测时间：{observed_at or '未知'}。"
        )
    except Exception as e:
        logger.warning("实时天气查询失败: %s", e)
        return f"实时天气查询失败：{e}"


def _resolve_tavily_config(cfg: Optional[Any] = None) -> tuple:
    api_key = (
        getattr(cfg, "search_api_key", "")
        or os.environ.get("AGI_SEARCH_API_KEY", "")
        or os.environ.get("TAVILY_API_KEY", "")
    )
    api_url = (
        getattr(cfg, "search_api_url", "")
        or os.environ.get("AGI_SEARCH_API_URL", "")
        or os.environ.get("TAVILY_API_URL", "")
        or "https://api.tavily.com/search"
    )
    normalized = api_url.rstrip("/")
    if normalized in {"https://tavily.com", "https://www.tavily.com"}:
        api_url = "https://api.tavily.com/search"
    elif normalized == "https://api.tavily.com":
        api_url = "https://api.tavily.com/search"
    return api_key, api_url


def search_web(args: Dict[str, str], cfg: Optional[Any] = None) -> str:
    query = args.get("query", "")
    if not query:
        return "请提供搜索关键词"
    api_key, api_url = _resolve_tavily_config(cfg)
    if not api_key:
        return "Tavily 搜索未配置：请设置 AGI_SEARCH_API_KEY 或 TAVILY_API_KEY。"

    payload = {
        "query": query,
        "search_depth": "basic",
        "include_answer": True,
        "max_results": int(args.get("max_results", 3) or 3),
    }
    try:
        resp = requests.post(
            api_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning("Tavily 搜索失败: %s", e)
        return f"Tavily 搜索失败：{e}"

    lines = [f"Tavily 搜索结果：{query}"]
    if data.get("answer"):
        lines.append(f"摘要：{data['answer']}")
    for idx, item in enumerate(data.get("results") or [], 1):
        title = item.get("title") or item.get("url") or f"结果 {idx}"
        url = item.get("url", "")
        content = item.get("content", "")
        lines.append(f"{idx}. {title}\n{url}\n{content}".strip())
    return "\n\n".join(lines)


def rag_search(args: Dict[str, str]) -> str:
    query = args.get("query", "")
    return f"知识库检索结果：关于 '{query}' 的相关知识...（需要连接 RAG 引擎）"


def _format_exec_result(result: ExecResult) -> str:
    validation = result.validation
    level = validation.level
    if level == "block":
        return f"命令被拒绝\n原因：{validation.reason or '未知风险'}"
    if level == "warn" and result.exit_code == -2:
        violations = "、".join(validation.violations or [])
        return f"命令需要确认\n触发规则：{violations}\n确认无误后，请传入 confirm=true 重新执行。"

    lines = [
        f"沙箱后端: {result.backend} | 退出码: {result.exit_code} | 耗时: {result.duration_ms}ms",
        f"命令: {result.command}",
    ]
    if level == "warn":
        lines.append("警告级命令已执行：" + "、".join(validation.violations or []))
    if result.killed:
        lines.append("因超时被强制终止")
    if result.truncated:
        lines.append("输出过长已被截断")
    if result.stdout:
        lines.append("\nstdout\n```")
        lines.append(result.stdout.rstrip())
        lines.append("```")
    if result.stderr:
        lines.append("\nstderr\n```")
        lines.append(result.stderr.rstrip())
        lines.append("```")
    if not result.stdout and not result.stderr:
        lines.append("（无输出）")
    return "\n".join(lines)


def exec_command(args: Dict[str, Any], cfg: Optional[Any] = None) -> str:
    return _format_exec_result(exec_command_sandbox(args, cfg))


# ─────────────────────────────── 工具列表 ────────────────────────────────

def default_tools(cfg: Optional[Any] = None) -> List[Tool]:
    return [
        Tool(name="get_time", description="获取当前系统时间", params=[], func=get_time),
        Tool(
            name="get_weather",
            description="获取指定城市的天气信息",
            params=[{"name": "city", "type": "string", "description": "城市名称"}],
            func=lambda args: get_weather(args, cfg),
        ),
        Tool(
            name="search_web",
            description="执行网络搜索",
            params=[{"name": "query", "type": "string", "description": "搜索关键词"}],
            func=lambda args: search_web(args, cfg),
        ),
        Tool(
            name="rag_search",
            description="在知识库中检索相关信息",
            params=[{"name": "query", "type": "string", "description": "检索关键词"}],
            func=rag_search,
        ),
        Tool(
            name="exec_command",
            description="在受限沙箱中执行白名单终端命令；支持 local/docker 后端，危险命令会拒绝，警告级命令需 confirm=true",
            params=[
                {"name": "command", "type": "string", "description": "要执行的单条命令"},
                {"name": "confirm", "type": "boolean", "description": "警告级命令二次确认"},
            ],
            func=lambda args: exec_command(args, cfg),
        ),
    ]


# ─────────────────────────────── 工具调用器 ──────────────────────────────

class ToolExecutor:
    def __init__(self, tools: Optional[List[Tool]] = None):
        self.tools = tools if tools else default_tools()
        self._tool_map = {t.name: t for t in self.tools}

    def call(self, tool_name: str, args: Dict[str, str]) -> CallResult:
        return self.call_structured(tool_name, args).to_call_result()

    def call_structured(self, tool_name: str, args: Dict[str, str]) -> ToolResult:
        started = time.monotonic()
        if tool_name not in self._tool_map:
            return ToolResult(
                success=False,
                error=ToolError(code="not_found", message=f"工具 {tool_name} 不存在", retryable=False),
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata={"tool_name": tool_name},
            )

        tool = self._tool_map[tool_name]
        try:
            result = tool.func(args)
            payload = str(result)
            payload_json = None
            stripped = payload.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        payload_json = parsed
                except Exception:
                    payload_json = None
            return ToolResult(
                success=True,
                payload=payload,
                payload_json=payload_json,
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata={"tool_name": tool_name, "is_mcp": str(tool.is_mcp).lower()},
            )
        except Exception as e:
            logger.error("工具调用失败: %s", e)
            return ToolResult(
                success=False,
                error=ToolError(code="internal", message=str(e), retryable=True),
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata={"tool_name": tool_name, "is_mcp": str(tool.is_mcp).lower()},
            )

    def get_tool_descriptions(self) -> List[Dict[str, Any]]:
        descriptions = []
        for tool in self.tools:
            descriptions.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": [
                        {
                            "name": p["name"],
                            "type": p["type"],
                            "description": p.get("description", ""),
                        }
                        for p in tool.params
                    ],
                    "is_mcp": tool.is_mcp,
                }
            )
        return descriptions

    def add_tool(self, tool: Tool):
        self.tools.append(tool)
        self._tool_map[tool.name] = tool


# ─────────────────────────────── MCP 工具 ────────────────────────────────

def new_mcp_tool(name: str, description: str, params: List[Dict[str, str]], func: Callable) -> Tool:
    return Tool(name=name, description=description, params=params, func=func, is_mcp=True)
