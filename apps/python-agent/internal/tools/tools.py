# tools — 工具定义与调用（time / weather / search）
import json
import logging
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

_EXEC_ALLOWLIST = {
    "cat",
    "echo",
    "head",
    "ls",
    "node",
    "python",
    "python3",
    "pwd",
    "tail",
    "wc",
}

_EXEC_BLOCK_RULES = [
    (re.compile(r"rm\s+(-[rfRF]+\s+)?/"), "禁止删除根路径"),
    (re.compile(r"rm\s+-[rfRF]*r[fF]*\s"), "禁止 rm -rf"),
    (re.compile(r"\bdd\s+if="), "禁止 dd 设备写入"),
    (re.compile(r"\bmkfs\b"), "禁止格式化文件系统"),
    (re.compile(r"\bsudo\b"), "禁止 sudo"),
    (re.compile(r"\bsu\s"), "禁止 su"),
    (re.compile(r"\bchmod\s+[0-7]*7[0-7][0-7]\b"), "禁止 chmod 777"),
    (re.compile(r"\b(shutdown|reboot|halt|poweroff|init 0)\b"), "禁止系统关机/重启"),
    (re.compile(r"\bsystemctl\s+(stop|disable|mask)\b"), "禁止停止系统服务"),
    (re.compile(r"\$\("), "禁止命令替换 $()"),
    (re.compile("`"), "禁止反引号命令替换"),
    (re.compile(r"\beval\b"), "禁止 eval"),
    (re.compile(r"/etc/(passwd|shadow|sudoers|ssh)"), "禁止访问系统凭证文件"),
    (re.compile(r"~/?\.(ssh|aws|docker|kube)/"), "禁止访问凭证目录"),
    (re.compile(r"\.\./\.\./"), "禁止多级路径遍历"),
    (re.compile(r"\b(curl|wget|nc|netcat|ncat)\s.*http"), "禁止网络外联"),
    (re.compile(r"\bssh\b"), "禁止 SSH 连接"),
    (re.compile(r"\bkillall\b"), "禁止 killall"),
    (re.compile(r"\bnohup\b"), "禁止 nohup 后台驻留"),
]

_EXEC_WARN_RULES = [
    (re.compile(r"\brm\s"), "删除文件操作"),
    (re.compile(r">\s*\w"), "输出重定向"),
    (re.compile(r"\bkill\s"), "进程终止操作"),
    (re.compile(r"\bpip\s+install\b"), "安装 Python 包"),
    (re.compile(r"\bnpm\s+install\b"), "安装 Node 包"),
    (re.compile(r"\bapt(-get)?\s+install\b"), "安装系统包"),
    (re.compile(r";\s*\S"), "命令链（分号分隔）"),
    (re.compile(r"\|"), "管道符"),
    (re.compile(r"&&"), "条件命令链 &&"),
    (re.compile(r"\|\|"), "条件命令链 ||"),
]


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


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "确认", "是"}


def _validate_exec_command(command: str) -> Dict[str, Any]:
    command = str(command or "").strip()
    if not command:
        return {"level": "block", "reason": "命令不能为空", "violations": []}
    if len(command) > 500:
        return {"level": "block", "reason": "命令超过最大长度限制", "violations": []}
    try:
        argv = shlex.split(command)
    except ValueError as e:
        return {"level": "block", "reason": f"命令解析失败：{e}", "violations": []}
    if not argv:
        return {"level": "block", "reason": "命令不能为空", "violations": []}
    for pattern, reason in _EXEC_BLOCK_RULES:
        if pattern.search(command):
            return {"level": "block", "reason": reason, "violations": []}
    first = os.path.basename(argv[0])
    if first not in _EXEC_ALLOWLIST:
        return {"level": "block", "reason": f"白名单模式：命令 \"{first}\" 未在允许列表中", "violations": []}
    violations = [label for pattern, label in _EXEC_WARN_RULES if pattern.search(command)]
    if violations:
        return {"level": "warn", "reason": "", "violations": violations}
    return {"level": "safe", "reason": "", "violations": []}


def _format_exec_result(
    command: str,
    validation: Dict[str, Any],
    *,
    stdout: str = "",
    stderr: str = "",
    exit_code: int = 0,
    duration_ms: int = 0,
    killed: bool = False,
    truncated: bool = False,
) -> str:
    level = validation.get("level")
    if level == "block":
        return f"命令被拒绝\n原因：{validation.get('reason', '未知风险')}"
    if level == "warn" and exit_code == -2:
        violations = "、".join(validation.get("violations") or [])
        return f"命令需要确认\n触发规则：{violations}\n确认无误后，请传入 confirm=true 重新执行。"

    lines = [
        f"沙箱后端: local-restricted | 退出码: {exit_code} | 耗时: {duration_ms}ms",
        f"命令: {command}",
    ]
    if level == "warn":
        lines.append("警告级命令已执行：" + "、".join(validation.get("violations") or []))
    if killed:
        lines.append("因超时被强制终止")
    if truncated:
        lines.append("输出过长已被截断")
    if stdout:
        lines.append("\nstdout\n```")
        lines.append(stdout.rstrip())
        lines.append("```")
    if stderr:
        lines.append("\nstderr\n```")
        lines.append(stderr.rstrip())
        lines.append("```")
    if not stdout and not stderr:
        lines.append("（无输出）")
    return "\n".join(lines)


def exec_command(args: Dict[str, Any]) -> str:
    command = str(args.get("command", "")).strip()
    confirm = _truthy(args.get("confirm"))
    timeout_s = min(max(int(args.get("timeout_s", 10) or 10), 1), 30)
    max_output = min(max(int(args.get("max_output", 4000) or 4000), 200), 12000)
    validation = _validate_exec_command(command)

    if validation["level"] == "block":
        return _format_exec_result(command, validation, exit_code=-1)
    if validation["level"] == "warn" and not confirm:
        return _format_exec_result(command, validation, exit_code=-2)

    try:
        argv = shlex.split(command)
    except ValueError as e:
        blocked = {"level": "block", "reason": f"命令解析失败：{e}", "violations": []}
        return _format_exec_result(command, blocked, exit_code=-1)

    started = time.monotonic()
    killed = False
    try:
        proc = subprocess.run(
            argv,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        exit_code = int(proc.returncode)
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout or ""
        stderr = e.stderr or ""
        exit_code = -9
        killed = True
    duration_ms = int((time.monotonic() - started) * 1000)
    combined_len = len(stdout) + len(stderr)
    truncated = combined_len > max_output
    if truncated:
        stdout = stdout[:max_output]
        remaining = max(0, max_output - len(stdout))
        stderr = stderr[:remaining]
    return _format_exec_result(
        command,
        validation,
        stdout=stdout,
        stderr=stderr,
        exit_code=exit_code,
        duration_ms=duration_ms,
        killed=killed,
        truncated=truncated,
    )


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
            description="在受限本地沙箱中执行白名单终端命令；危险命令会拒绝，警告级命令需 confirm=true",
            params=[
                {"name": "command", "type": "string", "description": "要执行的单条命令"},
                {"name": "confirm", "type": "boolean", "description": "警告级命令二次确认"},
            ],
            func=exec_command,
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
