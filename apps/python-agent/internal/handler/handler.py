# handler — HTTP API 路由处理（FastAPI + Pydantic + CORS）
import logging
import os
import asyncio
import hashlib
import ipaddress
import json
import re
import socket
import threading
import time
import uuid
from collections import defaultdict, deque
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config.config import APIConfig
from internal.agent.agent import ChatOptions, Response, UnifiedAgent
from internal.auth import AuthService, TokenError
from internal.domain import normalize_attachment_contexts
from internal.infra.infra import Infrastructure
from internal.multimodal import MultimodalService
from internal.memory.conversation import redact_persisted_content
from internal.observability import observe_http_request
from internal.quality import FeedbackValidationError, QualityFeedbackService
from internal.middleware import ContextDelegationMiddleware
from internal.repositories import (
    InfrastructureSnapshotRepository,
    InfrastructureWorkspaceFileRepository,
)
from internal.runtime import PostgresRunQueue
from internal.runtime import GraphCheckpointError
from internal.sandbox import sandbox_status
from internal.services import (
    ChatCommand,
    ChatService,
    DOCUMENT_INGEST_KIND,
    DocumentIngestService,
    PAPER_REPRODUCTION_KIND,
    PaperReproductionService,
    ReadOnlyRecoveryService,
    RecoveryCheckpointNotFound,
    RecoveryLeaseActive,
    RESEARCH_REPORT_KIND,
    SANDBOX_TASK_KIND,
    ResearchReportService,
    SandboxTaskService,
)
from internal.skills import PaperDailyDigestRunner
from internal.tools.tools import ToolError, ToolResult

logger = logging.getLogger(__name__)

_DEPENDENCY_NAMES = ("postgresql", "milvus", "elasticsearch", "kafka", "neo4j")
_ANONYMOUS_SESSION_HEADER = "x-anonymous-session"
_ANONYMOUS_SESSION_COOKIE = "agi_anon_session"
_ANONYMOUS_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_anonymous_session_context: ContextVar[str] = ContextVar("anonymous_session", default="")


def _normalize_anonymous_session(value: str) -> str:
    candidate = str(value or "").strip()
    return candidate if _ANONYMOUS_SESSION_RE.fullmatch(candidate) else ""


def _anonymous_owner_id() -> str:
    """Return a server-owned, non-guessable scope for the current guest session."""
    session_id = _normalize_anonymous_session(_anonymous_session_context.get())
    if not session_id:
        # Direct callers without HTTP context receive an isolated one-request
        # owner. They can never fall back to the shared legacy default_user.
        session_id = uuid.uuid4().hex
    return "anon_" + hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]


def _dependency_health(inf: Infrastructure, cfg: APIConfig) -> Dict[str, Any]:
    states = {name: str(getattr(inf.ready, name, "unknown") or "unknown") for name in _DEPENDENCY_NAMES}
    configured = {
        "postgresql": bool(getattr(cfg, "pg_host", "")),
        "milvus": bool(getattr(cfg, "milvus_host", "")),
        "elasticsearch": bool(getattr(cfg, "es_addresses", [])),
        "kafka": bool(getattr(cfg, "kafka_brokers", [])),
        "neo4j": bool(getattr(cfg, "neo4j_enabled", False)),
    }
    degraded = [name for name in _DEPENDENCY_NAMES if configured[name] and states[name] != "connected"]
    return {"states": states, "configured": configured, "degraded": degraded}


def _required_dependencies(cfg: APIConfig) -> List[str]:
    configured = os.environ.get("AGI_READY_REQUIRED")
    if configured is None:
        return ["postgresql"] if getattr(cfg, "pg_host", "") else []
    requested = [item.strip().lower() for item in configured.split(",") if item.strip()]
    return list(dict.fromkeys(item for item in requested if item in _DEPENDENCY_NAMES))


def _postgres_is_live(inf: Infrastructure) -> bool:
    if str(getattr(inf.ready, "postgresql", "")) != "connected":
        return False
    connection = getattr(inf, "_pg", None)
    if connection is None:
        return False
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            return cursor.fetchone()[0] == 1
    except Exception:
        return False


def _readiness_health(inf: Infrastructure, cfg: APIConfig) -> Dict[str, Any]:
    health = _dependency_health(inf, cfg)
    required = _required_dependencies(cfg)
    unavailable = []
    for name in required:
        available = _postgres_is_live(inf) if name == "postgresql" else health["states"][name] == "connected"
        if not available:
            unavailable.append(name)
    return {**health, "required": required, "unavailable": unavailable, "ready": not unavailable}


def _private_mcp_endpoints_allowed() -> bool:
    return str(os.environ.get("AGI_MCP_ALLOW_PRIVATE_ENDPOINTS", "")).strip().lower() in {"1", "true", "yes", "on"}


def _validate_mcp_endpoint(endpoint: str) -> str:
    parsed = urlparse(str(endpoint or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("MCP endpoint 仅支持有效的 http/https 地址")
    if parsed.username or parsed.password:
        raise ValueError("MCP endpoint 不允许在 URL 中携带账号密码")
    if _private_mcp_endpoints_allowed():
        return parsed.geturl()
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)}
    except socket.gaierror as exc:
        raise ValueError(f"MCP endpoint 域名无法解析：{exc}") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError("MCP endpoint 默认禁止访问本机、内网或保留地址；开发环境可显式设置 AGI_MCP_ALLOW_PRIVATE_ENDPOINTS=true")
    return parsed.geturl()


def _call_mcp_endpoint(endpoint: str, args: Dict[str, Any]) -> ToolResult:
    started = time.monotonic()
    metadata = {"backend": "mcp", "endpoint": endpoint}
    try:
        safe_endpoint = _validate_mcp_endpoint(endpoint)
        response = requests.post(safe_endpoint, json=args, timeout=(3, 15))
        metadata["status_code"] = str(response.status_code)
        payload = response.text[:1_000_000]
        if response.status_code >= 400:
            retryable = response.status_code >= 500
            return ToolResult(
                success=False,
                payload=payload,
                error=ToolError(
                    code="http_5xx" if retryable else "http_4xx",
                    message=f"MCP 返回 HTTP {response.status_code}",
                    retryable=retryable,
                ),
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata=metadata,
            )
        return ToolResult(
            success=True,
            payload=payload,
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata=metadata,
        )
    except requests.Timeout as exc:
        return ToolResult(
            success=False,
            error=ToolError(code="timeout", message=f"MCP 请求超时：{exc}", retryable=True),
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata=metadata,
        )
    except requests.RequestException as exc:
        return ToolResult(
            success=False,
            error=ToolError(code="network", message=f"MCP 请求失败：{exc}", retryable=True),
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata=metadata,
        )
    except ValueError as exc:
        return ToolResult(
            success=False,
            error=ToolError(code="endpoint_blocked", message=str(exc), retryable=False),
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata=metadata,
        )


# ─── 请求 / 响应 模型 ──────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户输入")
    use_rag: bool = False
    use_web: bool = False
    selected_tools: Optional[List[str]] = None
    explicit: bool = False
    user_id: str = "default_user"
    session_id: str = Field(default="default", min_length=1, max_length=128)
    intent_override: str = ""
    intent_override_note: str = ""
    multimodal_context: List[Dict[str, str]] = Field(default_factory=list)
    memory_mode: str = Field(default="persistent", pattern="^(persistent|temporary)$")
    selected_document_ids: List[str] = Field(default_factory=list, max_length=100)


class ResumeRequest(BaseModel):
    instruction: str = ""
    use_rag: bool = False
    use_web: bool = False
    selected_tools: Optional[List[str]] = None
    explicit: bool = True
    user_id: str = "default_user"
    session_id: str = Field(default="default", min_length=1, max_length=128)


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=64)


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    retrieve_only: bool = False
    top_k: int = Field(default=0, ge=0, le=50)
    disable_rerank: bool = False
    candidate_top_k: int = Field(default=0, ge=0, le=300)
    user_id: str = "default_user"


class DocumentDeleteRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)


class DocumentHashDeleteRequest(BaseModel):
    doc_hash: str = Field(..., min_length=1)


class DocumentCreateRequest(BaseModel):
    document_id: str = ""
    title: str = "Agent Document"
    doc_type: str = "markdown"
    source: str = "api_document"
    created_by: str = "api"
    content_md: str = Field(..., min_length=1)
    summary: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)
    ingest_to_rag: bool = True


class DocumentIngestRequest(BaseModel):
    version_id: str = ""


class ResearchTaskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=12000)


class PaperReproductionTaskRequest(BaseModel):
    source_file_id: str = Field(..., min_length=1, max_length=160)
    commands: List[str] = Field(default_factory=list, max_length=3)
    expected_metrics: Dict[str, float] = Field(default_factory=dict)
    confirm_execution: bool = False
    tolerance: float = Field(default=0.05, ge=0.0, le=1.0)


class SandboxTaskRequest(BaseModel):
    command: str = Field(..., min_length=1, max_length=500)
    confirm: bool = False
    timeout_s: int = Field(default=60, ge=1, le=300)


class DocumentMetadataUpdateRequest(BaseModel):
    title: Optional[str] = None
    source_url: Optional[str] = None
    language: Optional[str] = None
    domain: Optional[str] = None
    tags: Optional[List[str]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MemoryQuarantineRequest(BaseModel):
    id: int = Field(..., gt=0)
    reason: str = ""


class MCPParam(BaseModel):
    name: str
    description: str = ""
    required: bool = False


class MCPRegisterRequest(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = ""
    endpoint: str = Field(..., min_length=1)
    params: List[Dict[str, Any]] = Field(default_factory=list)


class MCPTestRequest(BaseModel):
    endpoint: str = Field(..., min_length=1)


class SkillInstallRequest(BaseModel):
    skill_id: str = Field(..., min_length=1)


class SkillToggleRequest(BaseModel):
    skill_id: str = Field(..., min_length=1)
    enabled: bool = True


class PaperDailyRunRequest(BaseModel):
    mode: str = "dry-run"
    date: str = ""
    per_track: int = Field(default=2, ge=1, le=2)
    mailto: str = ""
    force_new: bool = False


def resolve_selected_paper_upload(
    rows: List[Dict[str, Any]],
    selected_document_ids: List[str],
) -> List[Dict[str, Any]]:
    selected = {
        str(item or "").strip()
        for item in (selected_document_ids or [])
        if str(item or "").strip()
    }
    if not selected:
        return []
    return [
        row for row in (rows or [])
        if str(row.get("kind") or "") == "upload"
        and (
            str(row.get("document_id") or "") in selected
            or str(row.get("file_id") or "") in selected
        )
    ]


class PaperDailyScheduleRequest(BaseModel):
    enabled: bool = True
    time_local: str = "08:00"
    timezone: str = "Asia/Shanghai"
    mailto: str = ""


class FeedbackRequest(BaseModel):
    rating: str = Field(..., pattern="^(up|down)$")
    reason: str = ""
    comment: str = Field(default="", max_length=1000)
    session_id: str = Field(default="default", max_length=128)
    message_id: str = Field(..., min_length=1, max_length=128)
    task_id: str = Field(default="", max_length=128)
    trace_id: str = Field(default="", max_length=128)
    artifact_id: str = Field(default="", max_length=128)
    document_id: str = Field(default="", max_length=128)
    model: str = Field(default="", max_length=128)
    provider: str = Field(default="", max_length=128)
    parser_version: str = Field(default="", max_length=128)
    rag_version: str = Field(default="", max_length=128)
    skill_version: str = Field(default="", max_length=128)
    signals: Dict[str, Any] = Field(default_factory=dict)


class QualityCaseCreateRequest(BaseModel):
    feedback_id: str = Field(..., min_length=1, max_length=128)


class QualityCaseReviewRequest(BaseModel):
    review_status: str
    root_cause: str = ""
    review_note: str = Field(default="", max_length=1000)
    baseline_version: str = Field(default="", max_length=128)
    candidate_version: str = Field(default="", max_length=128)
    regression_status: str = Field(default="pending", max_length=64)


# ─── 工具函数 ───────────────────────────────────────────────────────────────

def extract_text_from_file(file: UploadFile, content: bytes) -> str:
    try:
        from internal.attachments import StructuredAttachmentParser
        return StructuredAttachmentParser().parse(
            str(file.filename or "attachment"), content, str(file.content_type or ""),
        ).evidence_text()
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc


def _response_to_dict(resp: Response) -> Dict[str, Any]:
    # Compatibility export kept for existing tests and local integrations.
    return ChatService.response_to_dict(resp)


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _chunk_text(text: str, size: int = 36) -> List[str]:
    if not text:
        return []
    step = max(1, int(size))
    return [text[i:i + step] for i in range(0, len(text), step)]


def _workspace_file_public(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: item.get(key)
        for key in (
            "file_id", "kind", "filename", "content_type", "sha256",
            "size_bytes", "status", "document_id", "error", "metadata",
            "created_at", "updated_at",
        )
    }


def _rag_results_payload(results: List[dict]) -> List[dict]:
    return [
        {
            "content": r.get("content", ""),
            "score": r.get("score", 0),
            "source": r.get("source", "unknown"),
            "external_chunk_id": r.get("external_chunk_id", ""),
            "doc_id": r.get("doc_id", ""),
            "title": r.get("title", ""),
            "source_path": r.get("source_path", ""),
            "source_url": r.get("source_url", ""),
            "language": r.get("language", ""),
            "domain": r.get("domain", ""),
            "metadata": r.get("metadata", {}) if isinstance(r.get("metadata", {}), dict) else {},
            "meta_tag_score": r.get("meta_tag_score", 0),
            "scores": r.get("scores", {}) if isinstance(r.get("scores", {}), dict) else {},
        }
        for r in results
    ]


def _rag_context_preview(results: List[dict], max_chars: int = 560) -> str:
    if not results:
        return ""
    lines = []
    used = 0
    for item in results[:3]:
        title = item.get("title") or item.get("source_path") or item.get("external_chunk_id") or "知识片段"
        content = (item.get("content") or item.get("parent_content") or "").strip().replace("\n", " ")
        line = f"{title}: {content[:180]}"
        if used + len(line) > max_chars:
            break
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


def _snapshot_replay_payload(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    state = snapshot.get("state") or {}
    timeline = []
    for idx, event in enumerate(state.get("events") or [], 1):
        timeline.append({
            "index": idx,
            "kind": event.get("event", "event"),
            "label": event.get("name") or event.get("event", "event"),
            "tool": event.get("tool", ""),
            "timestamp": event.get("ts"),
            "payload": event,
        })
    if not timeline:
        for idx, step in enumerate(state.get("steps") or [], 1):
            timeline.append({
                "index": idx,
                "kind": step.get("type", "step"),
                "label": step.get("content", "")[:80] or step.get("type", "step"),
                "tool": step.get("tool", ""),
                "timestamp": None,
                "payload": step,
            })
    return {
        "task_id": snapshot.get("task_id") or state.get("task_id", ""),
        "query": state.get("query", ""),
        "mode": state.get("mode", state.get("response_mode", "")),
        "status": state.get("status", "saved"),
        "phase": state.get("phase", ""),
        "created_at": snapshot.get("created_at"),
        "timeline": timeline,
        "snapshot": state,
        "success": True,
    }


def _is_user_visible_snapshot(snapshot: Dict[str, Any]) -> bool:
    state = snapshot.get("state") if isinstance(snapshot.get("state"), dict) else {}
    values = (
        str(snapshot.get("task_id") or ""),
        str(state.get("task_id") or ""),
        str(state.get("query") or ""),
        str(state.get("user_id") or state.get("user") or ""),
    )
    hidden_markers = ("client_smoke", "client-smoke-ok")
    return not any(marker in value for marker in hidden_markers for value in values)


def _snapshot_owner(snapshot: Dict[str, Any]) -> str:
    state = snapshot.get("state") if isinstance(snapshot.get("state"), dict) else {}
    return str(state.get("user_id") or snapshot.get("user_id") or "").strip()


def _snapshot_owned_by(snapshot: Dict[str, Any], user_id: str) -> bool:
    owner = _snapshot_owner(snapshot)
    if owner:
        return owner == str(user_id or "default_user")
    # Legacy snapshots predate ownership metadata. Keep them visible only to
    # the legacy default user instead of leaking them to every guest profile.
    return str(user_id or "default_user") == "default_user"


def _resolve_user_scope(
    auth: AuthService,
    authorization: Optional[str],
    fallback: str = "default_user",
    *,
    auth_required: bool = False,
) -> str:
    """Resolve request ownership without allowing anonymous user impersonation."""
    if not authorization:
        if auth_required:
            raise HTTPException(
                status_code=401,
                detail={"code": "missing_token", "error": "缺少 Authorization 头"},
            )
        # Never trust query/body user_id without an authenticated token. The
        # browser session is resolved by middleware from a random session
        # header/cookie and is therefore isolated from other anonymous users.
        return _anonymous_owner_id()
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail={"code": "invalid_token", "error": "无效的 Authorization 头"},
        )
    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = auth.verify_token(token)
        return str(payload.get("sub") or fallback or "default_user")
    except TokenError as exc:
        raise HTTPException(
            status_code=401,
            detail={"code": "invalid_token", "error": str(exc)},
        ) from exc


def _snapshot_trace_payload(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    state = snapshot.get("state") if isinstance(snapshot.get("state"), dict) else {}
    replay = _snapshot_replay_payload(snapshot)
    started_at = float(state.get("started_at") or 0)
    finished_at = float(state.get("completed_at") or state.get("interrupted_at") or state.get("updated_at") or 0)
    duration_ms = max(0, int((finished_at - started_at) * 1000)) if started_at and finished_at else 0
    status = str(state.get("status") or "saved")
    return {
        "success": True,
        "task_id": replay.get("task_id", ""),
        "user_id": _snapshot_owner(snapshot),
        "query": replay.get("query", ""),
        "mode": replay.get("mode", ""),
        "status": status,
        "phase": state.get("phase", ""),
        "duration_ms": duration_ms,
        "started_at": state.get("started_at"),
        "completed_at": state.get("completed_at"),
        "interrupted_at": state.get("interrupted_at"),
        "error": state.get("error", ""),
        "interrupted": bool(state.get("interrupted", False)),
        "timeline": replay.get("timeline", []),
        "graph": state.get("graph") if isinstance(state.get("graph"), dict) else {"nodes": [], "edges": []},
        "steps": state.get("steps") if isinstance(state.get("steps"), list) else [],
        "tool_call": state.get("tool_call") if isinstance(state.get("tool_call"), dict) else None,
        "replan": state.get("replan") if isinstance(state.get("replan"), dict) else None,
        "intent_shadow": state.get("intent_shadow") if isinstance(state.get("intent_shadow"), dict) else {},
        "recovery": {
            "replayable": bool(replay.get("timeline")),
            "resumable": status.lower() in {"failed", "interrupted", "completed"},
        },
        "created_at": snapshot.get("created_at"),
    }


def _build_artifact_items(
    documents: List[Dict[str, Any]],
    paper_tasks: List[Dict[str, Any]],
    snapshots: List[Dict[str, Any]],
    *,
    user_id: str,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    for document in documents:
        document_id = str(document.get("id") or document.get("doc_id") or document.get("doc_hash") or "").strip()
        if not document_id:
            continue
        title = str(document.get("title") or document.get("name") or "未命名文档").strip()
        version = int(document.get("latest_version") or 0)
        chunk_count = int(document.get("rag_chunk_count") or document.get("chunk_count") or 0)
        items.append({
            "id": f"document:{document_id}",
            "kind": "document",
            "title": title,
            "subtitle": f"v{version}" if version else (f"{chunk_count} 个知识切片" if chunk_count else "技术文档"),
            "status": str(document.get("rag_index_status") or document.get("status") or "available"),
            "source": str(document.get("source") or document.get("source_path") or "document_library"),
            "created_at": document.get("created_at"),
            "updated_at": document.get("updated_at") or document.get("created_at"),
            "document_id": document_id,
            "action": "open_document",
            "metadata": {
                "doc_type": document.get("doc_type") or "document",
                "version": version,
                "chunk_count": chunk_count,
            },
        })

    for task in paper_tasks:
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            continue
        status = str(task.get("status") or "saved")
        paper_count = int(task.get("paper_count") or 0)
        artifacts = task.get("artifacts") if isinstance(task.get("artifacts"), dict) else {}
        common = {
            "status": status,
            "source": "paper-daily-digest",
            "created_at": task.get("created_at"),
            "updated_at": task.get("updated_at") or task.get("finished_at") or task.get("created_at"),
            "task_id": task_id,
            "metadata": {
                "date": task.get("date") or "",
                "paper_count": paper_count,
                "progress": int(task.get("progress") or 0),
                "stage": task.get("stage") or "",
            },
        }
        report_path = str(artifacts.get("report") or "").strip()
        if report_path:
            items.append({
                **common,
                "id": f"paper:{task_id}:report",
                "kind": "paper_report",
                "title": Path(report_path).name or "论文前沿日报.docx",
                "subtitle": f"{paper_count or len(artifacts.get('pdfs') or [])} 篇论文 · Word 日报",
                "action": "download",
                "download_path": f"/api/skills/paper-daily-digest/tasks/{task_id}/artifacts/report",
            })
        pdf_paths = list(artifacts.get("pdfs") or [])
        for index, pdf_path in enumerate(pdf_paths):
            items.append({
                **common,
                "id": f"paper:{task_id}:pdf:{index}",
                "kind": "paper_pdf",
                "title": Path(str(pdf_path or "")).name or f"论文 {index + 1}.pdf",
                "subtitle": "开放获取论文 PDF" if report_path else "失败任务保留的开放获取论文 PDF",
                "action": "download",
                "download_path": f"/api/skills/paper-daily-digest/tasks/{task_id}/artifacts/pdf-{index}",
            })
        if not report_path and not pdf_paths:
            items.append({
                **common,
                "id": f"paper:{task_id}:task",
                "kind": "paper_task",
                "title": f"论文日报 · {task.get('date') or '未指定日期'}",
                "subtitle": str(task.get("message") or "论文任务尚未生成可下载产物"),
                "action": "none",
            })

    sandbox_by_signature: Dict[str, Dict[str, Any]] = {}
    ordered_snapshots = sorted(
        snapshots,
        key=lambda item: str(item.get("created_at") or ""),
        reverse=True,
    )
    for snapshot in ordered_snapshots:
        if not _is_user_visible_snapshot(snapshot) or not _snapshot_owned_by(snapshot, user_id):
            continue
        state = snapshot.get("state") if isinstance(snapshot.get("state"), dict) else {}
        tool_call = state.get("tool_call") if isinstance(state.get("tool_call"), dict) else {}
        if str(tool_call.get("tool_name") or "") != "exec_command":
            continue
        payload = tool_call.get("payload_json") if isinstance(tool_call.get("payload_json"), dict) else {}
        command = str(payload.get("command") or (tool_call.get("params") or {}).get("command") or "命令执行").strip()
        stdout = str(payload.get("stdout") or "").strip()
        stderr = str(payload.get("stderr") or "").strip()
        status = str(state.get("status") or ("completed" if tool_call.get("success") else "failed"))
        signature = json.dumps([command, stdout[:500], stderr[:500], status], ensure_ascii=False)
        existing = sandbox_by_signature.get(signature)
        if existing is not None:
            metadata = existing.setdefault("metadata", {})
            metadata["repeat_count"] = int(metadata.get("repeat_count") or 1) + 1
            continue
        task_id = str(snapshot.get("task_id") or state.get("task_id") or "").strip()
        if not task_id:
            continue
        item = {
            "id": f"sandbox:{task_id}",
            "kind": "sandbox_run",
            "title": command[:100],
            "subtitle": str(state.get("query") or "沙箱执行记录")[:160],
            "status": status,
            "source": "docker_sandbox",
            "created_at": snapshot.get("created_at"),
            "updated_at": snapshot.get("created_at"),
            "task_id": task_id,
            "action": "replay_task",
            "preview": (stdout or stderr)[:500],
            "metadata": {
                "backend": payload.get("backend") or "",
                "exit_code": payload.get("exit_code"),
                "duration_ms": payload.get("duration_ms"),
                "repeat_count": 1,
            },
        }
        items.append(item)
        sandbox_by_signature[signature] = item

    items.sort(key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""), reverse=True)
    return items


def _stream_stage_plan(req: ChatRequest) -> List[Dict[str, str]]:
    if req.selected_tools:
        return [
            {"stage": "route", "message": "正在匹配工具并准备执行..."},
            {"stage": "tool", "message": "正在执行工具并等待结果..."},
            {"stage": "compose", "message": "正在整理工具结果..."},
        ]
    if req.use_rag:
        return [
            {"stage": "route", "message": "正在进入知识库模式..."},
            {"stage": "retrieve", "message": "正在检索 Milvus / Elasticsearch / Neo4j..."},
            {"stage": "compose", "message": "正在融合候选并构造上下文..."},
            {"stage": "generate", "message": "正在基于上下文生成答案..."},
        ]
    return [
        {"stage": "route", "message": "正在进入直接对话模式..."},
        {"stage": "generate", "message": "正在调用模型生成回答..."},
    ]


def _stream_heartbeat_payload(req: ChatRequest, cfg: APIConfig, elapsed_ms: int) -> Dict[str, Any]:
    if req.use_rag:
        elapsed_s = elapsed_ms / 1000.0
        rewrite_timeout = max(0, int(getattr(cfg, "rag_rewrite_timeout_ms", 0) or 0)) / 1000.0
        kg_timeout = max(0, int(getattr(cfg, "kg_search_timeout_ms", 0) or 0)) / 1000.0
        search_timeout = max(1, int(getattr(cfg, "rag_search_timeout_ms", 12000) or 12000)) / 1000.0
        generation_timeout = max(1, int(getattr(cfg, "rag_generation_timeout_ms", 20000) or 20000)) / 1000.0
        if elapsed_s <= max(1.0, rewrite_timeout + 1.0):
            stage, message = "rewrite", "正在分析问题并准备检索..."
        elif elapsed_s <= max(2.0, rewrite_timeout + kg_timeout + 2.0):
            stage, message = "retrieve", "正在检索 Milvus / Elasticsearch / Neo4j..."
        elif elapsed_s <= search_timeout + max(2.0, rewrite_timeout + kg_timeout):
            stage, message = "fuse", "正在融合候选片段并构造上下文..."
        elif elapsed_s <= search_timeout + generation_timeout:
            stage, message = "generate", "已拿到检索结果，正在生成答案..."
        else:
            stage, message = "fallback", "生成较慢，正在准备可用的检索兜底答案..."
        return {"stage": stage, "message": message, "elapsed_ms": elapsed_ms}
    if req.selected_tools:
        return {
            "stage": "tool",
            "message": "工具仍在执行，完成后会直接返回结果...",
            "elapsed_ms": elapsed_ms,
        }
    return {
        "stage": "generate",
        "message": "模型仍在生成回答...",
        "elapsed_ms": elapsed_ms,
    }


def _stream_compat_events(data: Dict[str, Any]) -> List[tuple[str, Dict[str, Any]]]:
    events: List[tuple[str, Dict[str, Any]]] = []
    mode = str(data.get("mode") or "chat")
    events.append(("route", {"mode": mode}))
    if data.get("extracted_info"):
        events.append(("memory", {"extracted_info": data.get("extracted_info", "")}))
    if data.get("tool_call"):
        events.append(("tool_call", data.get("tool_call") or {}))
    if data.get("search_results"):
        events.append(("rag_result", {"search_results": data.get("search_results") or []}))
    if data.get("rag_diagnostics"):
        events.append(("rag_diagnostics", data.get("rag_diagnostics") or {}))
    for chunk in _chunk_text(data.get("answer", "")):
        events.append(("token", {"content": chunk}))
    events.append(("done", data))
    return events


def _stream_runtime_events(data: Dict[str, Any]) -> List[tuple[str, Dict[str, Any]]]:
    task = data.get("task") if isinstance(data.get("task"), dict) else {}
    graph = task.get("graph") if isinstance(task.get("graph"), dict) else {}
    events: List[tuple[str, Dict[str, Any]]] = []
    if graph.get("nodes"):
        events.append(("graph_ready", {
            "nodes": graph.get("nodes") or [],
            "edges": graph.get("edges") or [],
        }))

    step_idx = 0
    for event in task.get("events") or []:
        if event.get("event") != "step":
            continue
        step_idx += 1
        node_id = f"step_{step_idx}"
        tool = str(event.get("tool") or "")
        step_payload = {
            "type": "Action" if tool else "Thought",
            "content": event.get("name") or f"步骤 {step_idx}",
            "tool": tool,
            "params": None,
        }
        events.append(("node_start", {"id": node_id, "tool": tool}))
        events.append(("step", step_payload))
        events.append(("node_done", {"id": node_id, "tool": tool, "status": "done"}))

    replan = task.get("replan") if isinstance(task.get("replan"), dict) else None
    if replan:
        events.append(("replan", replan))
    return events


# ─── 路由组装 ───────────────────────────────────────────────────────────────

def setup_routes(agent: UnifiedAgent, inf: Infrastructure, cfg: APIConfig) -> FastAPI:
    app = FastAPI(title="AGI Assistant", version="1.0")
    production = str(getattr(cfg, "deployment_env", "development") or "development").lower() == "production"
    auth_secret = str(os.environ.get("AGI_AUTH_SECRET") or "")
    if production:
        security_errors = []
        if len(auth_secret.encode("utf-8")) < 32 or auth_secret == "local-dev-auth-secret-change-me-32b":
            security_errors.append("AGI_AUTH_SECRET 必须是至少 32 字节的非默认随机值")
        if not bool(getattr(cfg, "auth_required", False)):
            security_errors.append("生产环境必须开启 AGI_AUTH_REQUIRED")
        if str(os.environ.get("AGI_TLS_TERMINATED") or "").lower() not in {"1", "true", "yes", "on"}:
            security_errors.append("生产环境必须由 HTTPS 反向代理终止 TLS，并设置 AGI_TLS_TERMINATED=true")
        configured_origins = list(getattr(cfg, "cors_origins", None) or [])
        if not configured_origins or "*" in configured_origins:
            security_errors.append("生产环境必须显式配置 AGI_CORS_ORIGINS，且不能使用 *")
        if security_errors:
            raise RuntimeError("生产安全门禁未通过：" + "；".join(security_errors))
    auth = AuthService(inf, secret=auth_secret or None)
    quality_feedback = QualityFeedbackService(inf)
    snapshot_repository = InfrastructureSnapshotRepository(inf)
    interrupted_hybrid_shadows = snapshot_repository.mark_interrupted_hybrid_shadows()
    if interrupted_hybrid_shadows:
        logger.info(
            "已将 %d 条未完成 Hybrid Intent Shadow 标记为 service_interrupted",
            interrupted_hybrid_shadows,
        )
    workspace_repository = InfrastructureWorkspaceFileRepository(
        inf,
        root=Path(str(getattr(cfg, "file_workspace_root", "") or Path(__file__).resolve().parents[2] / "data" / "workspace")),
        enabled=bool(getattr(cfg, "file_workspace_enabled", False)),
    )
    # The Agent keeps the same Infrastructure fallback for direct unit tests
    # and integrations that construct it without the HTTP application.
    agent.snapshot_repository = snapshot_repository
    agent.workspace_file_repository = workspace_repository
    document_run_queue = None
    document_ingest_service = None
    if bool(getattr(cfg, "document_ingest_worker_enabled", False)):
        if not workspace_repository.enabled:
            raise RuntimeError("大文档后台入库要求先启用 AGI_FILE_WORKSPACE_ENABLED")
        document_run_queue = PostgresRunQueue(
            inf,
            kind=DOCUMENT_INGEST_KIND,
            worker_count=max(1, int(getattr(cfg, "document_ingest_workers", 1) or 1)),
            lease_seconds=max(10, int(getattr(cfg, "document_ingest_lease_seconds", 30) or 30)),
            heartbeat_interval_seconds=max(
                0.25,
                float(getattr(cfg, "document_ingest_heartbeat_interval_seconds", 1) or 1),
            ),
        )
        document_ingest_service = DocumentIngestService(
            agent, inf, workspace_repository, document_run_queue,
        )
        document_run_queue.start(document_ingest_service.run_queued)
    research_run_queue = None
    research_report_service = None
    if bool(getattr(cfg, "research_report_worker_enabled", False)):
        if not workspace_repository.enabled:
            raise RuntimeError("研究报告后台化要求先启用 AGI_FILE_WORKSPACE_ENABLED")
        research_run_queue = PostgresRunQueue(
            inf,
            kind=RESEARCH_REPORT_KIND,
            worker_count=max(1, int(getattr(cfg, "research_report_workers", 1) or 1)),
            lease_seconds=max(10, int(getattr(cfg, "research_report_lease_seconds", 60) or 60)),
            heartbeat_interval_seconds=max(
                0.25, float(getattr(cfg, "research_report_heartbeat_interval_seconds", 1) or 1),
            ),
        )
        research_report_service = ResearchReportService(
            agent, inf, workspace_repository, research_run_queue,
        )
        research_run_queue.start(research_report_service.run_queued)
    reproduction_run_queue = None
    paper_reproduction_service = None
    if bool(getattr(cfg, "paper_reproduction_worker_enabled", False)):
        if not workspace_repository.enabled:
            raise RuntimeError("论文复现后台化要求先启用 AGI_FILE_WORKSPACE_ENABLED")
        reproduction_run_queue = PostgresRunQueue(
            inf,
            kind=PAPER_REPRODUCTION_KIND,
            worker_count=max(1, int(getattr(cfg, "paper_reproduction_workers", 1) or 1)),
            lease_seconds=max(
                10,
                int(getattr(cfg, "paper_reproduction_lease_seconds", 120) or 120),
            ),
            heartbeat_interval_seconds=max(
                0.25,
                float(
                    getattr(cfg, "paper_reproduction_heartbeat_interval_seconds", 1)
                    or 1
                ),
            ),
        )
        paper_reproduction_service = PaperReproductionService(
            cfg, inf, workspace_repository, reproduction_run_queue,
        )
        reproduction_run_queue.start(paper_reproduction_service.run_queued)
    sandbox_run_queue = None
    sandbox_task_service = None
    if bool(getattr(cfg, "sandbox_task_worker_enabled", False)):
        if not workspace_repository.enabled:
            raise RuntimeError("长耗时沙箱后台化要求先启用 AGI_FILE_WORKSPACE_ENABLED")
        sandbox_run_queue = PostgresRunQueue(
            inf,
            kind=SANDBOX_TASK_KIND,
            worker_count=max(1, int(getattr(cfg, "sandbox_task_workers", 1) or 1)),
            lease_seconds=max(10, int(getattr(cfg, "sandbox_task_lease_seconds", 30) or 30)),
            heartbeat_interval_seconds=max(
                0.25, float(getattr(cfg, "sandbox_task_heartbeat_interval_seconds", 1) or 1),
            ),
        )
        sandbox_task_service = SandboxTaskService(
            cfg, inf, workspace_repository, sandbox_run_queue,
        )
        sandbox_run_queue.start(sandbox_task_service.run_queued)
    skillhub = agent.skillhub
    paper_run_queue = None
    if bool(getattr(cfg, "background_runs_enabled", False)):
        paper_run_queue = PostgresRunQueue(
            inf,
            kind="paper_daily",
            worker_count=max(1, int(getattr(cfg, "background_run_workers", 1) or 1)),
        )
    paper_daily_runner = PaperDailyDigestRunner(
        llm=agent.llm, skillhub=skillhub,
        output_root=os.environ.get("AGI_PAPER_OUTPUT_ROOT", ""),
        usage_recorder=getattr(inf, "record_usage_event", None),
        run_queue=paper_run_queue,
    )
    agent.paper_daily_runner = paper_daily_runner
    if paper_run_queue is not None:
        paper_run_queue.start(paper_daily_runner.run_queued)

    @app.on_event("shutdown")
    def shutdown_run_queues():
        if paper_run_queue is not None:
            paper_run_queue.shutdown()
        if document_run_queue is not None:
            document_run_queue.shutdown()
        if research_run_queue is not None:
            research_run_queue.shutdown()
        if reproduction_run_queue is not None:
            reproduction_run_queue.shutdown()
        if sandbox_run_queue is not None:
            sandbox_run_queue.shutdown()
    multimodal_service = MultimodalService(
        agent.llm,
        output_root=Path(os.environ.get("AGI_MULTIMODAL_OUTPUT_ROOT") or Path(__file__).resolve().parents[2] / "data" / "multimodal"),
        max_bytes=max(1, int(getattr(cfg, "upload_max_mb", 20))) * 1024 * 1024,
        web_enhancer=agent.enhance_image_with_web,
    )
    agent.multimodal_service = multimodal_service

    # CORS：开发期允许全部，生产可由 cfg.cors_origins 收紧
    origins = getattr(cfg, "cors_origins", None) or ["http://127.0.0.1:8080", "http://localhost:8080"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Task-ID", "Server-Timing"],
    )

    rate_lock = threading.RLock()
    rate_buckets: Dict[str, deque] = defaultdict(deque)
    rate_limit = max(1, int(getattr(cfg, "chat_rate_limit_per_minute", 60) or 60))

    @app.middleware("http")
    async def isolate_anonymous_session(request: Request, call_next):
        supplied = request.headers.get(_ANONYMOUS_SESSION_HEADER) or request.cookies.get(_ANONYMOUS_SESSION_COOKIE) or ""
        session_id = _normalize_anonymous_session(supplied)
        generated = not bool(session_id)
        if generated:
            session_id = uuid.uuid4().hex
        context_token = _anonymous_session_context.set(session_id)
        try:
            response = await call_next(request)
            if generated:
                response.set_cookie(
                    _ANONYMOUS_SESSION_COOKIE,
                    session_id,
                    httponly=True,
                    secure=production,
                    samesite="lax",
                )
            return response
        finally:
            _anonymous_session_context.reset(context_token)

    @app.middleware("http")
    async def bounded_api_rate_limit(request, call_next):
        if request.method == "POST" and request.url.path in {"/api/chat", "/api/chat/stream", "/api/upload", "/api/multimodal/analyze", "/api/multimodal/analyze-batch", "/api/skills/paper-daily-digest/run"}:
            auth_header = str(request.headers.get("authorization") or "")
            anonymous_session = _normalize_anonymous_session(request.headers.get(_ANONYMOUS_SESSION_HEADER) or request.cookies.get(_ANONYMOUS_SESSION_COOKIE) or "")
            remote = str(getattr(request.client, "host", "unknown") or "unknown")
            identity = hashlib.sha256((auth_header or anonymous_session or remote).encode("utf-8")).hexdigest()[:24]
            now = time.monotonic()
            with rate_lock:
                bucket = rate_buckets[identity]
                while bucket and now - bucket[0] >= 60:
                    bucket.popleft()
                if len(bucket) >= rate_limit:
                    return JSONResponse(status_code=429, content={"detail": {"code": "rate_limit", "error": "请求过于频繁，请稍后重试"}})
                bucket.append(now)
        return await call_next(request)

    @app.middleware("http")
    async def request_observability(request: Request, call_next):
        return await observe_http_request(request, call_next, logger)

    @app.get("/health")
    async def health():
        dependency_health = _dependency_health(inf, cfg)
        return {
            "status": "degraded" if dependency_health["degraded"] else "ok",
            **dependency_health["states"],
            "configured": dependency_health["configured"],
            "degraded_dependencies": dependency_health["degraded"],
        }

    @app.get("/healthz", response_class=PlainTextResponse)
    async def healthz():
        return "ok"

    @app.get("/readyz", response_class=PlainTextResponse)
    async def readyz():
        readiness = _readiness_health(inf, cfg)
        if readiness["ready"]:
            return PlainTextResponse("ready", status_code=200)
        missing = ",".join(readiness["unavailable"])
        return PlainTextResponse(f"not ready: {missing}", status_code=503)

    @app.get("/api/sandbox/status")
    async def api_sandbox_status():
        return {"success": True, "sandbox": sandbox_status(cfg)}

    def _user_id_from_auth(
        authorization: Optional[str],
        fallback: str = "default_user",
        *,
        require_auth: bool = False,
    ) -> str:
        return _resolve_user_scope(
            auth,
            authorization,
            fallback,
            auth_required=require_auth or bool(getattr(cfg, "auth_required", False)),
        )

    def _check_token_quota(user_id: str) -> Dict[str, Any]:
        usage = inf.daily_usage(user_id) if hasattr(inf, "daily_usage") else {"input_tokens": 0, "output_tokens": 0}
        if int(usage.get("input_tokens") or 0) >= int(getattr(cfg, "user_daily_input_tokens", 1_000_000)):
            raise HTTPException(status_code=429, detail={"code": "input_token_quota", "error": "今日输入 Token 配额已用完"})
        if int(usage.get("output_tokens") or 0) >= int(getattr(cfg, "user_daily_output_tokens", 250_000)):
            raise HTTPException(status_code=429, detail={"code": "output_token_quota", "error": "今日输出 Token 配额已用完"})
        return usage

    @app.post("/api/feedback", status_code=201)
    async def create_feedback(
        req: FeedbackRequest,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id)
        try:
            event = await asyncio.to_thread(quality_feedback.create_feedback, owner, req.model_dump())
        except FeedbackValidationError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_feedback", "error": str(exc)})
        return {"success": True, "feedback": event}

    @app.get("/api/feedback")
    async def list_feedback(
        user_id: str = "default_user",
        limit: int = 100,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id)
        events = await asyncio.to_thread(quality_feedback.list_feedback, owner, limit)
        return {"success": True, "feedback": events}

    @app.delete("/api/feedback/{feedback_id}")
    async def delete_feedback(
        feedback_id: str,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id)
        deleted = await asyncio.to_thread(quality_feedback.delete_feedback, owner, feedback_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="反馈不存在")
        return {"success": True, "deleted": True}

    @app.post("/api/quality/cases", status_code=201)
    async def create_quality_case(
        req: QualityCaseCreateRequest,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id)
        try:
            case = await asyncio.to_thread(quality_feedback.create_case, owner, req.feedback_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="反馈不存在")
        return {"success": True, "case": case}

    @app.get("/api/quality/cases")
    async def list_quality_cases(
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id)
        cases = await asyncio.to_thread(quality_feedback.list_cases, owner)
        return {"success": True, "cases": cases}

    @app.patch("/api/quality/cases/{case_id}")
    async def review_quality_case(
        case_id: str,
        req: QualityCaseReviewRequest,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id)
        try:
            case = await asyncio.to_thread(quality_feedback.review_case, owner, case_id, req.model_dump())
        except KeyError:
            raise HTTPException(status_code=404, detail="质量样本不存在")
        except FeedbackValidationError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_review", "error": str(exc)})
        return {"success": True, "case": case}

    @app.get("/api/quality/export")
    async def export_quality_fixtures(
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id)
        package = await asyncio.to_thread(quality_feedback.export_reviewed, owner)
        return {"success": True, **package}

    def _record_chat_usage(user_id: str, data: Dict[str, Any]) -> None:
        if str(user_id or "").startswith("anon_"):
            return
        usage = dict(data.get("usage") or {})
        if hasattr(inf, "record_usage_event"):
            inf.record_usage_event(
                user_id, "chat", input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0), cost=float(usage.get("estimated_cost") or 0.0),
                metadata={"mode": data.get("mode") or "chat"},
            )

    chat_service = ChatService(
        agent,
        usage_recorder=_record_chat_usage,
        middlewares=[
            ContextDelegationMiddleware(
                lambda trace: logger.debug(
                    "chat context middleware trace: %s",
                    json.dumps(trace, ensure_ascii=False),
                )
            )
        ],
    )
    recovery_service = ReadOnlyRecoveryService(agent, agent.run_repository)

    def _persist_attachment_contexts(
        result: Dict[str, Any],
        *,
        user_id: str,
        session_id: str,
        prompt: str,
        scope: str,
    ) -> None:
        if scope != "session" or str(user_id or "").startswith("anon_"):
            return
        if not hasattr(inf, "save_attachment_context"):
            return
        raw_items = result.get("items") if isinstance(result.get("items"), list) else [result]
        contexts = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            artifact = item.get("artifact") if isinstance(item.get("artifact"), dict) else {}
            contexts.append({
                "attachment_id": item.get("attachment_id") or artifact.get("artifact_id") or "",
                "artifact_id": artifact.get("artifact_id") or "",
                "kind": item.get("kind") or "document",
                "document_kind": item.get("document_kind") or "",
                "filename": item.get("filename") or "附件",
                "mime_type": item.get("mime_type") or "",
                "prompt": redact_persisted_content(prompt),
                "answer": redact_persisted_content(item.get("answer") or ""),
                "parser": item.get("parser") or item.get("parser_version") or "",
                "sha256": item.get("sha256") or "",
                "scope": "session",
            })
        for context in normalize_attachment_contexts(contexts):
            inf.save_attachment_context(user_id, session_id, context, limit=8)

    def _chat_command(req: ChatRequest, user_id: str, runtime_task_id: str = "") -> ChatCommand:
        stored_contexts: List[Dict[str, Any]] = []
        if hasattr(inf, "list_attachment_contexts") and not str(user_id or "").startswith("anon_"):
            stored_contexts = inf.list_attachment_contexts(
                user_id,
                agent._normalize_session_id(req.session_id),
                limit=8,
            )
        return ChatCommand(
            message=req.message,
            use_rag=req.use_rag,
            use_web=req.use_web,
            selected_tools=req.selected_tools,
            explicit=req.explicit,
            user_id=user_id,
            session_id=req.session_id,
            intent_override=req.intent_override,
            intent_override_note=req.intent_override_note,
            multimodal_context=normalize_attachment_contexts([*stored_contexts, *req.multimodal_context]),
            memory_mode=req.memory_mode,
            selected_document_ids=req.selected_document_ids,
            runtime_task_id=runtime_task_id,
        )

    async def _maybe_submit_background_chat(req: ChatRequest, user_id: str) -> Optional[Dict[str, Any]]:
        compact = re.sub(r"\s+", "", str(req.message or "").lower())
        research_markers = ("生成研究报告", "多agent研究报告", "多智能体研究报告", "深度研究报告", "后台研究")
        reproduction_markers = ("复现论文", "论文复现", "复现实验", "科研复现")
        sandbox_markers = ("后台执行命令", "后台运行命令", "长耗时沙箱")
        if str(user_id or "").startswith("anon_") and any(
            marker in compact for marker in (*research_markers, *reproduction_markers, *sandbox_markers)
        ):
            return {
                "success": False,
                "mode": "auth_required",
                "answer": "该操作会创建可恢复的后台任务和产物，请先登录后再运行。匿名会话不会持久化任务或文件。",
                "error_code": "authentication_required",
            }
        if any(marker in compact for marker in reproduction_markers):
            if paper_reproduction_service is None:
                return {
                    "success": False,
                    "mode": "paper_reproduction_unavailable",
                    "answer": "论文复现评估当前未启用，请检查后台 Worker 与文件工作区配置。",
                    "error_code": "paper_reproduction_unavailable",
                }
            source_rows = await asyncio.to_thread(
                workspace_repository.list, owner_id=user_id, limit=200,
            )
            matches = resolve_selected_paper_upload(source_rows, req.selected_document_ids)
            if len(matches) != 1:
                return {
                    "success": False,
                    "mode": "paper_source_required",
                    "answer": (
                        "请只选择一篇已上传并完成入库的论文，再发送“复现论文”。"
                        if not matches
                        else "一次只能复现一篇论文，请取消多余的文档选择后重试。"
                    ),
                    "error_code": "paper_source_required",
                }
            task = await asyncio.to_thread(
                paper_reproduction_service.submit,
                str(matches[0].get("file_id") or ""),
                user_id,
            )
            return {
                "success": True,
                "mode": "background",
                "answer": (
                    "论文复现就绪度评估已进入后台任务。当前只提取代码、数据、环境和指标证据，"
                    "不会执行论文中的命令；需要执行时请通过任务 API 显式提供命令并确认。"
                ),
                "background_task": task,
                "task": {
                    "task_id": task["task_id"],
                    "status": "queued",
                    "mode": PAPER_REPRODUCTION_KIND,
                },
            }
        if research_report_service is not None and any(marker in compact for marker in research_markers):
            task = await asyncio.to_thread(research_report_service.submit, req.message, user_id)
            return {
                "success": True,
                "mode": "background",
                "answer": "研究报告已进入后台任务，可在产物工作区的“任务”中查看进度、取消或下载结果。",
                "background_task": task,
                "task": {"task_id": task["task_id"], "status": "queued", "mode": "research_report"},
            }
        if sandbox_task_service is not None and any(marker in compact for marker in sandbox_markers):
            params = agent._parse_tool_params("exec_command", req.message)
            task = await asyncio.to_thread(
                sandbox_task_service.submit,
                str(params.get("command") or req.message),
                user_id,
                confirm=bool(req.explicit),
                timeout_s=60,
            )
            return {
                "success": True,
                "mode": "background",
                "answer": "沙箱命令已进入后台任务，可在产物工作区的“任务”中查看进度或取消。",
                "background_task": task,
                "task": {"task_id": task["task_id"], "status": "queued", "mode": "sandbox_exec"},
            }
        return None

    def _payload_from_auth(authorization: Optional[str]) -> Dict[str, Any]:
        if not authorization:
            raise HTTPException(status_code=401, detail={"code": "missing_token", "error": "缺少 Authorization 头"})
        if not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail={"code": "invalid_token", "error": "无效的 Authorization 头"})
        token = authorization.split(" ", 1)[1].strip()
        try:
            return auth.verify_token(token)
        except TokenError as e:
            raise HTTPException(status_code=401, detail={"code": "invalid_token", "error": str(e)})

    @app.post("/api/auth/register")
    async def auth_register(req: AuthRequest):
        try:
            return auth.register(req.username, req.password)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error("注册失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/auth/login")
    async def auth_login(req: AuthRequest):
        try:
            return auth.login(req.username, req.password)
        except ValueError as e:
            raise HTTPException(status_code=401, detail=str(e))
        except Exception as e:
            logger.error("登录失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/auth/me")
    async def auth_me(authorization: Optional[str] = Header(default=None)):
        payload = _payload_from_auth(authorization)
        return {
            "user_id": str(payload.get("sub") or ""),
            "username": str(payload.get("username") or ""),
            "expires_at": int(payload.get("exp") or 0),
            "success": True,
        }

    @app.delete("/api/auth/me")
    async def auth_delete_me(authorization: Optional[str] = Header(default=None)):
        payload = _payload_from_auth(authorization)
        owner = str(payload.get("sub") or "")
        if hasattr(inf, "list_background_runs"):
            rows = await asyncio.to_thread(inf.list_background_runs, owner, limit=200)
            active = [row for row in rows if str(row.get("status") or "") in {"queued", "running", "cancel_requested"}]
            if active:
                raise HTTPException(status_code=409, detail="仍有后台任务正在运行，请先取消或等待完成")
        if workspace_repository.enabled:
            rows = await asyncio.to_thread(workspace_repository.list, owner_id=owner, limit=200)
            for row in rows:
                await asyncio.to_thread(workspace_repository.delete, str(row.get("file_id") or ""), owner_id=owner)
        await asyncio.to_thread(paper_daily_runner.purge_user, owner)
        await asyncio.to_thread(skillhub.purge_user, owner)
        deleted = await asyncio.to_thread(inf.delete_user_account, owner)
        if not deleted:
            raise HTTPException(status_code=500, detail="账号删除失败，数据未确认清理完成")
        with getattr(agent, "_profile_lock", threading.RLock()):
            getattr(agent, "_profiles", {}).pop(owner, None)
            getattr(agent, "_user_locks", {}).pop(owner, None)
        return {"success": True, "deleted": True}

    @app.post("/api/chat")
    async def chat(req: ChatRequest, authorization: Optional[str] = Header(default=None)):
        try:
            user_id = _user_id_from_auth(authorization, req.user_id)
            _check_token_quota(user_id)
            background = await _maybe_submit_background_chat(req, user_id)
            if background is not None:
                return background
            return await asyncio.to_thread(chat_service.process, _chat_command(req, user_id))
        except HTTPException:
            raise
        except Exception as e:
            logger.error("聊天接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/chat/cancel")
    async def chat_cancel(
        task_id: str = "",
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        try:
            scoped_user_id = _user_id_from_auth(authorization, user_id)
            cancelled_count = agent.cancel(task_id, scoped_user_id)
            return {
                "ok": True,
                "success": True,
                "task_id": task_id,
                "status": "cancel_requested" if cancelled_count else "idle",
                "cancelled_count": cancelled_count,
                "message": "已发送取消信号" if cancelled_count else "当前没有正在执行的任务",
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.error("取消聊天失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest, authorization: Optional[str] = Header(default=None)):
        user_id = _user_id_from_auth(authorization, req.user_id)
        _check_token_quota(user_id)
        stream_task_id = f"task_{uuid.uuid4().hex}"

        async def event_generator():
            started = time.monotonic()
            yield _sse_event("start", {"message": req.message, "task_id": stream_task_id})
            yield _sse_event("stage", {"stage": "received", "message": "已收到请求"})
            background = await _maybe_submit_background_chat(req, user_id)
            if background is not None:
                yield _sse_event("stage", {"stage": "queued", "message": background["answer"]})
                yield _sse_event("final", background)
                yield _sse_event("done", background)
                return
            token_queue: asyncio.Queue[str] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def on_token(chunk: str):
                if chunk:
                    loop.call_soon_threadsafe(token_queue.put_nowait, str(chunk))

            task = asyncio.create_task(
                asyncio.to_thread(
                    chat_service.process_stream,
                    _chat_command(req, user_id, stream_task_id),
                    on_token,
                )
            )
            stages = _stream_stage_plan(req)
            stage_idx = 0
            next_stage_at = time.monotonic()
            next_heartbeat_at = time.monotonic() + 2.0
            streamed_answer = False

            while not task.done() or not token_queue.empty():
                try:
                    chunk = await asyncio.wait_for(token_queue.get(), timeout=0.2)
                except asyncio.TimeoutError:
                    chunk = ""
                if chunk:
                    streamed_answer = True
                    yield _sse_event("token", {"content": chunk})
                    yield _sse_event("delta", {"text": chunk})
                    continue
                now = time.monotonic()
                if stage_idx < len(stages) and now >= next_stage_at:
                    yield _sse_event("stage", stages[stage_idx])
                    stage_idx += 1
                    next_stage_at = now + 0.5
                elif now >= next_heartbeat_at:
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    yield _sse_event("heartbeat", _stream_heartbeat_payload(req, cfg, elapsed_ms))
                    next_heartbeat_at = now + 2.0

            try:
                result = await task
            except Exception as e:
                logger.error("流式聊天接口错误: %s", e)
                yield _sse_event("error", {"message": str(e)})
                yield _sse_event("done", {"success": False})
                return

            # ChatService owns response serialization and usage recording for
            # both sync and streaming routes.  Keeping one result contract here
            # avoids a transport-only flag leaking back into the application boundary.
            data = result
            if req.use_rag and data.get("rag_diagnostics"):
                yield _sse_event("stage", {
                    "stage": "diagnostics",
                    "message": "检索完成，正在输出答案...",
                })
                yield _sse_event("rag_diagnostics", data.get("rag_diagnostics") or {})
            for event, payload in _stream_runtime_events(data):
                yield _sse_event(event, payload)
            for event, payload in _stream_compat_events(data):
                if event == "token":
                    if streamed_answer:
                        continue
                    yield _sse_event(event, payload)
                    yield _sse_event("delta", {"text": payload.get("content", "")})
                    await asyncio.sleep(0.005)
                elif event == "done":
                    continue
                else:
                    yield _sse_event(event, payload)
            yield _sse_event("stage", {"stage": "answer", "message": "正在输出回答..."})
            yield _sse_event("final", data)
            yield _sse_event("done", data)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Task-ID": stream_task_id,
            },
        )

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...), authorization: Optional[str] = Header(default=None)):
        workspace_file: Optional[Dict[str, Any]] = None
        user_id = "default_user"
        try:
            user_id = _user_id_from_auth(authorization, "default_user", require_auth=True)
            filename = str(file.filename or "Uploaded Document")
            from internal.attachments import DOCUMENT_SUFFIXES
            if Path(filename).suffix.lower() not in DOCUMENT_SUFFIXES:
                raise HTTPException(
                    status_code=415,
                    detail="支持文本、代码、PDF、DOCX、PPTX 和 XLSX 文件",
                )
            max_bytes = max(1, int(getattr(cfg, "upload_max_mb", 20))) * 1024 * 1024
            content = await file.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise HTTPException(status_code=413, detail=f"单个文件不能超过 {getattr(cfg, 'upload_max_mb', 20)} MB")
            daily = inf.daily_usage(user_id) if hasattr(inf, "daily_usage") else {"upload_bytes": 0}
            daily_limit = max(1, int(getattr(cfg, "user_daily_upload_mb", 100))) * 1024 * 1024
            if int(daily.get("upload_bytes") or 0) + len(content) > daily_limit:
                raise HTTPException(status_code=429, detail="今日上传容量配额已用完")
            if workspace_repository.enabled:
                try:
                    workspace_file = await asyncio.to_thread(
                        workspace_repository.stage,
                        content,
                        owner_id=user_id,
                        filename=filename,
                        content_type=str(file.content_type or "application/octet-stream"),
                    )
                except Exception as exc:
                    logger.warning("工作区 staging 失败，继续使用同步上传路径: %s", exc)
            if document_ingest_service is not None:
                if not workspace_file:
                    raise HTTPException(status_code=503, detail="原文件 staging 失败，无法安全启动后台入库")
                if hasattr(inf, "record_usage_event"):
                    inf.record_usage_event(
                        user_id, "upload", units=len(content),
                        metadata={"filename": filename, "background": True},
                    )
                queued = await asyncio.to_thread(
                    document_ingest_service.submit, workspace_file["file_id"], user_id,
                )
                return JSONResponse(
                    status_code=202,
                    content={
                        **queued,
                        "success": True,
                        "chunk_count": 0,
                        "title": filename,
                        "file_status": "staged",
                        "message": "文档已进入后台入库队列",
                    },
                )
            text = extract_text_from_file(file, content)
            if not text.strip():
                if workspace_file:
                    await asyncio.to_thread(
                        workspace_repository.mark,
                        workspace_file["file_id"], owner_id=user_id, status="failed", error="文件内容为空",
                    )
                result = {"chunk_count": 0, "success": False, "message": "文件内容为空"}
                if workspace_file:
                    result.update({"file_id": workspace_file["file_id"], "file_status": "failed"})
                return result
            if workspace_file:
                await asyncio.to_thread(
                    workspace_repository.mark, workspace_file["file_id"], owner_id=user_id, status="indexing",
                )
            chunk_count = await asyncio.to_thread(
                agent.rag_ingest,
                text,
                title=filename,
                source_path="upload",
                owner_id=user_id,
            )
            if chunk_count <= 0:
                if workspace_file:
                    await asyncio.to_thread(
                        workspace_repository.mark,
                        workspace_file["file_id"], owner_id=user_id, status="failed", error="知识库未写入任何 chunk",
                    )
                result = {
                    "chunk_count": 0,
                    "doc_id": "",
                    "title": filename,
                    "success": False,
                    "message": "上传未写入知识库，请确认 PostgreSQL/Elasticsearch 服务已启动",
                }
                if workspace_file:
                    result.update({"file_id": workspace_file["file_id"], "file_status": "failed"})
                return result
            docs = inf.list_uploaded_documents(limit=1, owner_id=user_id)
            latest_doc = docs[0] if docs else {}
            if hasattr(inf, "record_usage_event"):
                inf.record_usage_event(user_id, "upload", units=len(content), metadata={"filename": filename, "chunks": chunk_count})
            if workspace_file:
                await asyncio.to_thread(
                    workspace_repository.mark,
                    workspace_file["file_id"],
                    owner_id=user_id,
                    status="indexed",
                    document_id=str(latest_doc.get("doc_id") or ""),
                    metadata={"chunk_count": int(chunk_count)},
                )
            result = {
                "chunk_count": chunk_count,
                "doc_id": latest_doc.get("doc_id", ""),
                "title": filename,
                "success": True,
            }
            if workspace_file:
                result.update({"file_id": workspace_file["file_id"], "file_status": "indexed"})
            return result
        except HTTPException as exc:
            if workspace_file:
                await asyncio.to_thread(
                    workspace_repository.mark,
                    workspace_file["file_id"], owner_id=user_id, status="failed", error=str(exc.detail),
                )
            raise
        except Exception as e:
            if workspace_file:
                await asyncio.to_thread(
                    workspace_repository.mark,
                    workspace_file["file_id"], owner_id=user_id, status="failed", error=str(e),
                )
            logger.error("上传接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/uploaded-documents")
    async def uploaded_documents(limit: int = 50, authorization: Optional[str] = Header(default=None)):
        user_id = _user_id_from_auth(authorization, "default_user", require_auth=True)
        try:
            return {
                "documents": inf.list_uploaded_documents(limit=limit, owner_id=user_id),
                "success": True,
            }
        except Exception as e:
            logger.error("文档列表接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/workspace/files")
    async def workspace_files(
        limit: int = 50,
        authorization: Optional[str] = Header(default=None),
    ):
        if not workspace_repository.enabled:
            raise HTTPException(status_code=404, detail="文件工作区未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        rows = await asyncio.to_thread(workspace_repository.list, owner_id=owner, limit=limit)
        return {"success": True, "files": [_workspace_file_public(row) for row in rows]}

    @app.get("/api/workspace/files/{file_id}")
    async def workspace_file_detail(
        file_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        if not workspace_repository.enabled:
            raise HTTPException(status_code=404, detail="文件工作区未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        row = await asyncio.to_thread(workspace_repository.get, file_id, owner_id=owner)
        if not row:
            raise HTTPException(status_code=404, detail="工作区文件不存在")
        return {"success": True, "file": _workspace_file_public(row)}

    @app.get("/api/workspace/files/{file_id}/download")
    async def workspace_file_download(
        file_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        if not workspace_repository.enabled:
            raise HTTPException(status_code=404, detail="文件工作区未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        row = await asyncio.to_thread(workspace_repository.get, file_id, owner_id=owner)
        path = await asyncio.to_thread(workspace_repository.path_for, file_id, owner_id=owner)
        if not row or path is None:
            raise HTTPException(status_code=404, detail="工作区文件不存在")
        return FileResponse(
            path,
            filename=str(row.get("filename") or "artifact"),
            media_type=str(row.get("content_type") or "application/octet-stream").split(";", 1)[0],
        )

    def _workspace_file_has_active_run(row: Dict[str, Any]) -> bool:
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        run_id = str(metadata.get("run_id") or "")
        run_kind = str(metadata.get("run_kind") or "")
        if not run_id:
            return False
        kinds = [run_kind] if run_kind else [
            DOCUMENT_INGEST_KIND,
            RESEARCH_REPORT_KIND,
            PAPER_REPRODUCTION_KIND,
            SANDBOX_TASK_KIND,
        ]
        for kind in kinds:
            run = inf.get_background_run(run_id, str(row.get("user_id") or "default_user"), kind)
            if run and str(run.get("status") or "") in {"queued", "running", "cancel_requested"}:
                return True
        return False

    @app.delete("/api/workspace/files/{file_id}")
    async def workspace_file_delete(
        file_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        if not workspace_repository.enabled:
            raise HTTPException(status_code=404, detail="文件工作区未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        row = await asyncio.to_thread(workspace_repository.get, file_id, owner_id=owner)
        if not row:
            raise HTTPException(status_code=404, detail="工作区文件不存在")
        if await asyncio.to_thread(_workspace_file_has_active_run, row):
            raise HTTPException(status_code=409, detail="后台任务仍在使用该文件，请先取消或等待完成")
        document_id = str(row.get("document_id") or "")
        if str(row.get("kind") or "") == "upload" and document_id and hasattr(inf, "delete_uploaded_document_status"):
            rag_delete = await asyncio.to_thread(inf.delete_uploaded_document_status, document_id, owner_id=owner)
            if str(rag_delete.get("status") or "") != "completed":
                raise HTTPException(status_code=409, detail=rag_delete.get("error") or "知识库索引删除尚未完成")
        deleted = await asyncio.to_thread(workspace_repository.delete, file_id, owner_id=owner)
        if not deleted:
            raise HTTPException(status_code=500, detail="工作区文件删除失败，原文件已保留")
        return {"success": True, "file_id": file_id, "status": "deleted"}

    @app.post("/api/workspace/files/{file_id}/retry", status_code=202)
    async def workspace_file_retry(
        file_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        if document_ingest_service is None:
            raise HTTPException(status_code=404, detail="大文档后台入库未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        row = await asyncio.to_thread(workspace_repository.get, file_id, owner_id=owner)
        if not row or str(row.get("kind") or "") != "upload":
            raise HTTPException(status_code=404, detail="可重试的上传原文件不存在")
        if str(row.get("status") or "") not in {"failed", "staged"}:
            raise HTTPException(status_code=409, detail="只有失败或待处理的上传文件可以重试")
        return await asyncio.to_thread(document_ingest_service.submit, file_id, owner)

    @app.post("/api/workspace/cleanup")
    async def workspace_cleanup(authorization: Optional[str] = Header(default=None)):
        if not workspace_repository.enabled or not bool(getattr(cfg, "file_workspace_cleanup_enabled", False)):
            raise HTTPException(status_code=404, detail="文件工作区自动清理未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        result = await asyncio.to_thread(
            workspace_repository.cleanup_expired,
            owner_id=owner,
            retention_days=max(1, int(getattr(cfg, "file_workspace_retention_days", 30) or 30)),
        )
        return {"success": True, **result}

    def _background_public(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "task_id": str(row.get("run_id") or ""),
            "kind": str(row.get("kind") or ""),
            "status": str(row.get("status") or "queued"),
            "attempts": int(row.get("attempts") or 0),
            "error": str(row.get("last_error") or ""),
            "payload": dict(row.get("payload") or {}),
            "result": dict(row.get("result") or {}),
            "created_at": row.get("created_at"),
            "updated_at": row.get("updated_at"),
        }

    def _background_service_for(kind: str):
        return {
            DOCUMENT_INGEST_KIND: document_ingest_service,
            RESEARCH_REPORT_KIND: research_report_service,
            PAPER_REPRODUCTION_KIND: paper_reproduction_service,
            SANDBOX_TASK_KIND: sandbox_task_service,
        }.get(str(kind or ""))

    @app.post("/api/research/tasks", status_code=202)
    async def research_task_submit(
        req: ResearchTaskRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        if research_report_service is None:
            raise HTTPException(status_code=404, detail="多 Agent 研究报告后台任务未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        _check_token_quota(owner)
        return await asyncio.to_thread(research_report_service.submit, req.query, owner)

    @app.post("/api/reproduction/tasks", status_code=202)
    async def paper_reproduction_task_submit(
        req: PaperReproductionTaskRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        if paper_reproduction_service is None:
            raise HTTPException(status_code=404, detail="论文复现后台任务未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        try:
            return await asyncio.to_thread(
                paper_reproduction_service.submit,
                req.source_file_id,
                owner,
                commands=req.commands,
                expected_metrics=req.expected_metrics,
                confirm_execution=req.confirm_execution,
                tolerance=req.tolerance,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_reproduction_request", "error": str(exc)},
            ) from exc

    @app.post("/api/sandbox/tasks", status_code=202)
    async def sandbox_task_submit(
        req: SandboxTaskRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        if sandbox_task_service is None:
            raise HTTPException(status_code=404, detail="长耗时沙箱后台任务未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        return await asyncio.to_thread(
            sandbox_task_service.submit,
            req.command,
            owner,
            confirm=req.confirm,
            timeout_s=req.timeout_s,
        )

    @app.get("/api/background/tasks")
    async def background_tasks(
        limit: int = 50,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        rows = await asyncio.to_thread(
            inf.list_background_runs, owner, limit=max(1, min(int(limit or 50), 200)),
        ) if hasattr(inf, "list_background_runs") else []
        return {"success": True, "tasks": [_background_public(row) for row in rows]}

    @app.get("/api/background/tasks/{task_id}")
    async def background_task_detail(
        task_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        rows = await asyncio.to_thread(inf.list_background_runs, owner, limit=200)
        row = next((item for item in rows if str(item.get("run_id") or "") == task_id), None)
        if not row:
            raise HTTPException(status_code=404, detail="后台任务不存在")
        return {"success": True, "task": _background_public(row)}

    @app.get("/api/background/tasks/{task_id}/events")
    async def background_task_events(
        task_id: str,
        after_seq: int = 0,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        rows = await asyncio.to_thread(inf.list_background_runs, owner, limit=200)
        row = next((item for item in rows if str(item.get("run_id") or "") == task_id), None)
        if not row:
            raise HTTPException(status_code=404, detail="后台任务不存在")
        events = await asyncio.to_thread(
            inf.list_background_run_events, task_id, after_seq=max(0, int(after_seq or 0)),
        )
        return {
            "success": True,
            "events": events,
            "last_seq": int(events[-1]["seq"]) if events else max(0, int(after_seq or 0)),
        }

    @app.post("/api/background/tasks/{task_id}/cancel")
    async def background_task_cancel(
        task_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        rows = await asyncio.to_thread(inf.list_background_runs, owner, limit=200)
        row = next((item for item in rows if str(item.get("run_id") or "") == task_id), None)
        if not row:
            raise HTTPException(status_code=404, detail="后台任务不存在")
        service = _background_service_for(str(row.get("kind") or ""))
        kind = str(row.get("kind") or "")
        if kind == "paper_daily":
            await asyncio.to_thread(paper_daily_runner.cancel, task_id, user_id=owner)
        elif service is not None:
            await asyncio.to_thread(service.cancel, task_id, owner)
        else:
            raise HTTPException(status_code=409, detail="该任务类型当前未启用")
        updated = await asyncio.to_thread(inf.get_background_run, task_id, owner, kind)
        return {"success": True, "task": _background_public(updated or row)}

    @app.post("/api/background/tasks/{task_id}/retry", status_code=202)
    async def background_task_retry(
        task_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        rows = await asyncio.to_thread(inf.list_background_runs, owner, limit=200)
        row = next((item for item in rows if str(item.get("run_id") or "") == task_id), None)
        if not row:
            raise HTTPException(status_code=404, detail="后台任务不存在")
        if str(row.get("status") or "") not in {"failed", "cancelled", "interrupted"}:
            raise HTTPException(status_code=409, detail="只有失败、取消或中断任务可以重试")
        kind = str(row.get("kind") or "")
        payload = dict(row.get("payload") or {})
        if kind == DOCUMENT_INGEST_KIND and document_ingest_service is not None:
            result = await asyncio.to_thread(document_ingest_service.submit, str(payload.get("file_id") or ""), owner)
        elif kind == RESEARCH_REPORT_KIND and research_report_service is not None:
            result = await asyncio.to_thread(research_report_service.submit, str(payload.get("query") or ""), owner)
        elif kind == PAPER_REPRODUCTION_KIND and paper_reproduction_service is not None:
            result = await asyncio.to_thread(
                paper_reproduction_service.submit,
                str(payload.get("source_file_id") or ""),
                owner,
                commands=list(payload.get("commands") or []),
                expected_metrics=dict(payload.get("expected_metrics") or {}),
                confirm_execution=bool(payload.get("confirm_execution")),
                tolerance=float(payload.get("tolerance") or 0.05),
            )
        elif kind == SANDBOX_TASK_KIND and sandbox_task_service is not None:
            result = await asyncio.to_thread(
                sandbox_task_service.submit,
                str(payload.get("command") or ""),
                owner,
                confirm=bool(payload.get("confirm")),
                timeout_s=int(payload.get("timeout_s") or 60),
            )
        elif kind == "paper_daily":
            result = await asyncio.to_thread(paper_daily_runner.retry, task_id, user_id=owner)
        else:
            raise HTTPException(status_code=409, detail="该任务类型当前无法重试")
        return {"success": True, **result}

    @app.get("/api/document-ingest/tasks/{task_id}")
    async def document_ingest_status(
        task_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        if document_ingest_service is None:
            raise HTTPException(status_code=404, detail="大文档后台入库未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        try:
            result = await asyncio.to_thread(document_ingest_service.status, task_id, owner)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        run = result.get("run") or {}
        return {
            "success": True,
            "task_id": task_id,
            "status": result.get("status"),
            "attempts": int(run.get("attempts") or 0),
            "error": str(run.get("last_error") or ""),
            "file": _workspace_file_public(result.get("file") or {}),
        }

    @app.post("/api/document-ingest/tasks/{task_id}/cancel")
    async def document_ingest_cancel(
        task_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        if document_ingest_service is None:
            raise HTTPException(status_code=404, detail="大文档后台入库未启用")
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        try:
            result = await asyncio.to_thread(document_ingest_service.cancel, task_id, owner)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"success": True, "task_id": task_id, "status": result.get("status")}

    @app.post("/api/multimodal/analyze")
    async def multimodal_analyze(
        file: UploadFile = File(...),
        prompt: str = Form(default=""),
        language: str = Form(default="auto"),
        use_web: bool = Form(default=False),
        session_id: str = Form(default="default", max_length=128),
        scope: str = Form(default="session", max_length=32),
        authorization: Optional[str] = Header(default=None),
    ):
        user_id = _user_id_from_auth(authorization, "default_user", require_auth=True)
        _check_token_quota(user_id)
        max_bytes = max(1, int(getattr(cfg, "upload_max_mb", 20))) * 1024 * 1024
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(status_code=413, detail=f"单个附件不能超过 {getattr(cfg, 'upload_max_mb', 20)} MB")
        try:
            result = await asyncio.to_thread(
                multimodal_service.process,
                user_id=user_id,
                filename=str(file.filename or "attachment"),
                content=content,
                content_type=str(file.content_type or ""),
                prompt=prompt,
                language=language,
                use_web=use_web,
            )
            normalized_scope = "current_turn" if str(scope).strip().lower() == "current_turn" else "session"
            result["scope"] = normalized_scope
            normalized_session_id = agent._normalize_session_id(session_id)
            result["session_id"] = normalized_session_id
            _persist_attachment_contexts(
                result,
                user_id=user_id,
                session_id=normalized_session_id,
                prompt=prompt,
                scope=normalized_scope,
            )
            if hasattr(inf, "record_usage_event"):
                inf.record_usage_event(
                    user_id,
                    "multimodal_upload",
                    units=len(content),
                    metadata={
                        "filename": str(file.filename or "attachment"),
                        "kind": result.get("kind"),
                        "session_id": agent._normalize_session_id(session_id),
                        "scope": normalized_scope,
                        "web_requested": bool(use_web),
                        "web_enhanced": bool(result.get("web_enhanced")),
                        "vision_provider": str((result.get("provider_route") or {}).get("selected_provider") or ""),
                        "vision_model": str((result.get("provider_route") or {}).get("selected_model") or ""),
                        "vision_fallback_used": bool((result.get("provider_route") or {}).get("fallback_used")),
                    },
                )
            return result
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.error("多模态处理失败: %s", exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/multimodal/analyze-batch")
    async def multimodal_analyze_batch(
        files: List[UploadFile] = File(...),
        prompt: str = Form(default=""),
        language: str = Form(default="auto"),
        use_web: bool = Form(default=False),
        session_id: str = Form(default="default", max_length=128),
        scope: str = Form(default="session", max_length=32),
        authorization: Optional[str] = Header(default=None),
    ):
        user_id = _user_id_from_auth(authorization, "default_user", require_auth=True)
        _check_token_quota(user_id)
        if not 1 <= len(files) <= 5:
            raise HTTPException(status_code=422, detail="每次请选择 1 到 5 个附件")
        max_bytes = max(1, int(getattr(cfg, "upload_max_mb", 20))) * 1024 * 1024
        attachments = []
        total_bytes = 0
        for file in files:
            content = await file.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise HTTPException(status_code=413, detail=f"单个附件不能超过 {getattr(cfg, 'upload_max_mb', 20)} MB")
            total_bytes += len(content)
            attachments.append({
                "filename": str(file.filename or "attachment"),
                "content": content,
                "content_type": str(file.content_type or ""),
            })
        if total_bytes > max_bytes * 3:
            raise HTTPException(status_code=413, detail=f"多个附件合计不能超过 {(max_bytes * 3) // (1024 * 1024)} MB")
        try:
            result = await asyncio.to_thread(
                multimodal_service.process_many,
                user_id=user_id,
                attachments=attachments,
                prompt=prompt,
                language=language,
                use_web=use_web,
            )
            normalized_scope = "current_turn" if str(scope).strip().lower() == "current_turn" else "session"
            result["scope"] = normalized_scope
            normalized_session_id = agent._normalize_session_id(session_id)
            result["session_id"] = normalized_session_id
            _persist_attachment_contexts(
                result,
                user_id=user_id,
                session_id=normalized_session_id,
                prompt=prompt,
                scope=normalized_scope,
            )
            if hasattr(inf, "record_usage_event"):
                inf.record_usage_event(
                    user_id,
                    "multimodal_batch_upload",
                    units=total_bytes,
                    metadata={
                        "file_count": len(attachments),
                        "session_id": agent._normalize_session_id(session_id),
                        "scope": normalized_scope,
                        "web_requested": bool(use_web),
                        "web_enhanced": bool(result.get("web_enhanced")),
                        "attachment_ids": list(result.get("attachment_ids") or []),
                    },
                )
            return result
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.error("多附件处理失败: %s", exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/attachment-contexts")
    async def attachment_contexts(
        session_id: str = "default",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        normalized_session_id = agent._normalize_session_id(session_id)
        items = []
        if hasattr(inf, "list_attachment_contexts"):
            items = await asyncio.to_thread(
                inf.list_attachment_contexts,
                owner,
                normalized_session_id,
                limit=8,
            )
        return {
            "success": True,
            "session_id": normalized_session_id,
            "items": normalize_attachment_contexts(items),
        }

    @app.delete("/api/attachment-contexts")
    async def clear_attachment_contexts(
        session_id: str = "default",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        normalized_session_id = agent._normalize_session_id(session_id)
        deleted = 0
        if hasattr(inf, "delete_attachment_context"):
            deleted = await asyncio.to_thread(
                inf.delete_attachment_context,
                owner,
                normalized_session_id,
            )
        return {"success": True, "deleted": deleted, "session_id": normalized_session_id}

    @app.delete("/api/attachment-contexts/{attachment_id}")
    async def delete_attachment_context(
        attachment_id: str,
        session_id: str = "default",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        normalized_session_id = agent._normalize_session_id(session_id)
        deleted = 0
        if hasattr(inf, "delete_attachment_context"):
            deleted = await asyncio.to_thread(
                inf.delete_attachment_context,
                owner,
                normalized_session_id,
                attachment_id,
            )
        if not deleted:
            raise HTTPException(status_code=404, detail="附件上下文不存在")
        return {"success": True, "deleted": deleted, "attachment_id": attachment_id}

    @app.get("/api/multimodal/artifacts/{artifact_id}")
    async def multimodal_artifact(
        artifact_id: str,
        authorization: Optional[str] = Header(default=None),
    ):
        user_id = _user_id_from_auth(authorization, "default_user", require_auth=True)
        path = multimodal_service.artifact_for_user(user_id, artifact_id)
        if path is None:
            raise HTTPException(status_code=404, detail="多模态产物不存在或无权访问")
        return FileResponse(path, filename=f"multimodal_{artifact_id[:8]}.md", media_type="text/markdown; charset=utf-8")

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str, authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        try:
            if hasattr(inf, "delete_uploaded_document_status"):
                result = await asyncio.to_thread(inf.delete_uploaded_document_status, doc_id, owner_id=owner)
                return {**result, "success": result.get("status") == "completed", "accepted": True}
            deleted = await asyncio.to_thread(inf.delete_uploaded_document, doc_id)
            return {"deleted_chunks": deleted, "success": True, "status": "completed"}
        except Exception as e:
            logger.error("文档删除接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/documents/delete")
    async def delete_document_post(req: DocumentDeleteRequest, authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        try:
            if hasattr(inf, "delete_uploaded_document_status"):
                result = await asyncio.to_thread(inf.delete_uploaded_document_status, req.doc_id, owner_id=owner)
                return {**result, "success": result.get("status") == "completed", "accepted": True}
            deleted = await asyncio.to_thread(inf.delete_uploaded_document, req.doc_id)
            return {"deleted_chunks": deleted, "success": True, "status": "completed"}
        except Exception as e:
            logger.error("文档删除接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/docs/delete")
    async def delete_docs_post(req: DocumentHashDeleteRequest, authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        try:
            if hasattr(inf, "delete_uploaded_document_status"):
                result = await asyncio.to_thread(inf.delete_uploaded_document_status, req.doc_hash, owner_id=owner)
                return {"ok": result.get("status") == "completed", "doc_hash": req.doc_hash, **result, "success": result.get("status") == "completed"}
            deleted = await asyncio.to_thread(inf.delete_uploaded_document, req.doc_hash)
            return {"ok": True, "doc_hash": req.doc_hash, "deleted_chunks": deleted, "success": True}
        except Exception as e:
            logger.error("文档删除接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/rag/consistency")
    async def rag_consistency_audit(
        repair_orphans: bool = False,
        limit: int = 5000,
        authorization: Optional[str] = Header(default=None),
    ):
        _user_id_from_auth(authorization, "default_user", require_auth=bool(repair_orphans))
        try:
            if repair_orphans and str(os.environ.get("AGI_ALLOW_RAG_REPAIR") or "").lower() not in {"1", "true", "yes", "on"}:
                raise HTTPException(status_code=403, detail="修复操作需显式开启 AGI_ALLOW_RAG_REPAIR")
            return await asyncio.to_thread(inf.audit_rag_consistency, limit=limit, repair_orphans=repair_orphans)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/rag/consistency/retry")
    async def rag_consistency_retry(authorization: Optional[str] = Header(default=None)):
        _user_id_from_auth(authorization, "default_user", require_auth=True)
        return await asyncio.to_thread(inf.retry_rag_consistency_jobs, limit=50)

    def _owner_document_tool(owner: str, func, args: Dict[str, Any]):
        try:
            agent._activate_light_request_context(owner)
            return func(args)
        finally:
            agent._release_request_runtime()

    @app.get("/api/documents")
    async def documents_list(limit: int = 50, authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        bounded_limit = max(1, min(int(limit or 50), 200))
        docs = []
        if hasattr(inf, "list_documents"):
            docs = await asyncio.to_thread(inf.list_documents, limit=bounded_limit, owner_id=owner)
        if not docs and hasattr(inf, "list_uploaded_documents"):
            docs = await asyncio.to_thread(inf.list_uploaded_documents, limit=bounded_limit, owner_id=owner)
        rag_docs = []
        if hasattr(inf, "list_rag_documents"):
            # Fetch enough rows to enrich versioned documents even when the
            # visible list has already reached its requested limit.
            rag_docs = await asyncio.to_thread(inf.list_rag_documents, limit=200, owner_id=owner)
        indexed_by_source = {
            str(item.get("source_path") or ""): item
            for item in rag_docs
            if str(item.get("source_path") or "")
        }
        for item in docs:
            document_id = str(item.get("id") or item.get("doc_id") or "")
            indexed = indexed_by_source.get(f"document:{document_id}")
            if indexed:
                item.update({
                    "rag_index_status": "indexed",
                    "rag_doc_id": indexed.get("doc_id") or indexed.get("doc_hash") or "",
                    "rag_chunk_count": int(indexed.get("chunk_count") or 0),
                })
            elif item.get("latest_version_id"):
                item.update({"rag_index_status": "not_indexed", "rag_chunk_count": 0})
            elif item.get("chunk_count"):
                item.setdefault("rag_index_status", "indexed")
                item.setdefault("rag_chunk_count", int(item.get("chunk_count") or 0))
        if len(docs) < bounded_limit and rag_docs:
            seen = {str(item.get("id") or item.get("doc_id") or item.get("doc_hash") or "") for item in docs}
            linked_sources = {
                f"document:{str(item.get('id') or item.get('doc_id') or '')}"
                for item in docs
                if str(item.get("id") or item.get("doc_id") or "")
            }
            for item in rag_docs:
                key = str(item.get("id") or item.get("doc_id") or item.get("doc_hash") or "")
                if (key and key in seen) or str(item.get("source_path") or "") in linked_sources:
                    continue
                item.setdefault("rag_index_status", "indexed")
                item.setdefault("rag_chunk_count", int(item.get("chunk_count") or 0))
                docs.append(item)
                if len(docs) >= bounded_limit:
                    break
        return {"documents": docs, "success": True}

    @app.post("/api/documents")
    async def documents_create(req: DocumentCreateRequest, authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        if hasattr(inf, "write_document"):
            data = await asyncio.to_thread(
                inf.write_document,
                document_id=req.document_id,
                title=req.title,
                doc_type=req.doc_type,
                source=req.source,
                created_by=owner,
                content_md=req.content_md,
                summary=req.summary,
                metadata=req.metadata,
            )
            data["success"] = True
            if req.ingest_to_rag:
                ingest_result = await asyncio.to_thread(_owner_document_tool, owner, agent._tool_ingest_document, {
                    "document_id": data.get("document", {}).get("id", ""),
                    "version_id": data.get("version", {}).get("id", ""),
                    "title": req.title,
                })
                data["ingest"] = json.loads(ingest_result)
            return data

        result = await asyncio.to_thread(_owner_document_tool, owner, agent._tool_write_document, {
            "title": req.title,
            "content_md": req.content_md,
            "source": req.source or "api_document",
        })
        data = json.loads(result)
        if not data.get("success"):
            raise HTTPException(status_code=400, detail=data.get("error") or "文档写入失败")
        if req.document_id:
            data["requested_document_id"] = req.document_id
        data.update({
            "doc_type": req.doc_type,
            "created_by": owner,
            "summary": req.summary,
            "metadata": req.metadata,
        })
        return data

    @app.get("/api/documents/{document_id}")
    async def document_get(
        document_id: str,
        max_chunks: int = 100,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        if hasattr(inf, "get_document"):
            try:
                data = await asyncio.to_thread(inf.get_document, document_id, owner_id=owner)
                return {**data, "success": True}
            except Exception:
                # RAG-only documents predate the versioned document table. Let
                # the unified reader fall back to their indexed chunks.
                pass
        result = await asyncio.to_thread(
            _owner_document_tool,
            owner,
            agent._tool_read_document,
            {"document_id": document_id, "max_chunks": max(1, min(int(max_chunks or 100), 200))},
        )
        data = json.loads(result)
        if not data.get("success"):
            raise HTTPException(status_code=404, detail=data.get("error") or "文档不存在")
        return {
            "document": {
                "id": data.get("document_id") or document_id,
                "title": data.get("title") or "Document",
                "doc_type": "rag_chunks",
            },
            "version": {
                "id": "rag_chunks",
                "content_md": data.get("content") or "",
                "chunk_count": data.get("chunk_count", 0),
            },
            "success": True,
        }

    @app.post("/api/documents/{document_id}/ingest")
    async def document_ingest(
        document_id: str,
        req: DocumentIngestRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        if hasattr(inf, "get_document") or hasattr(inf, "get_document_version"):
            result = await asyncio.to_thread(_owner_document_tool, owner, agent._tool_ingest_document, {
                "document_id": document_id,
                "version_id": req.version_id,
            })
            data = json.loads(result)
            if not data.get("success"):
                raise HTTPException(status_code=400, detail=data.get("error") or "文档入库失败")
            return data

        read_result = await asyncio.to_thread(
            _owner_document_tool, owner, agent._tool_read_document,
            {"document_id": document_id, "max_chunks": 200},
        )
        read_data = json.loads(read_result)
        if not read_data.get("success"):
            raise HTTPException(status_code=404, detail=read_data.get("error") or "文档不存在")
        ingest_result = await asyncio.to_thread(_owner_document_tool, owner, agent._tool_write_document, {
            "title": read_data.get("title") or document_id,
            "content_md": read_data.get("content") or "",
            "source": f"document_ingest:{document_id}",
        })
        data = json.loads(ingest_result)
        data["source_document_id"] = document_id
        data["version_id"] = req.version_id or "rag_chunks"
        return data

    @app.patch("/api/documents/{document_id}/metadata")
    async def document_metadata_update(
        document_id: str,
        req: DocumentMetadataUpdateRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, "default_user", require_auth=True)
        updates = req.model_dump(exclude_none=True)
        try:
            result = await asyncio.to_thread(inf.update_rag_document_metadata, document_id, updates, owner_id=owner)
            return {**result, "success": True}
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            logger.error("文档元数据增量更新失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    def _rag_retrieve_request(req: RAGQueryRequest):
        try:
            agent._activate_light_request_context(req.user_id)
            return agent.rag_retrieve_with_diagnostics(
                req.question,
                req.top_k,
                req.disable_rerank,
                req.candidate_top_k,
            )
        finally:
            agent._release_request_runtime()

    def _rag_answer_request(req: RAGQueryRequest):
        try:
            agent._activate_light_request_context(req.user_id)
            return agent.rag_query_with_diagnostics(req.question)
        finally:
            agent._release_request_runtime()

    @app.post("/api/rag/query")
    async def rag_query(req: RAGQueryRequest, authorization: Optional[str] = Header(default=None)):
        try:
            req.user_id = _user_id_from_auth(authorization, req.user_id)
            if req.retrieve_only:
                results, context, diagnostics = await asyncio.to_thread(
                    _rag_retrieve_request,
                    req,
                )
                return {
                    "answer": "",
                    "context": context,
                    "results": _rag_results_payload(results),
                    "diagnostics": diagnostics,
                    "success": True,
                }
            answer, results, diagnostics = await asyncio.to_thread(_rag_answer_request, req)
            return {
                "answer": answer,
                "results": _rag_results_payload(results),
                "diagnostics": diagnostics,
                "success": True,
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.error("RAG 查询接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/tools/mcp")
    async def register_mcp_tool(req: MCPRegisterRequest, authorization: Optional[str] = Header(default=None)):
        try:
            _user_id_from_auth(authorization, "default_user", require_auth=True)
            name = req.name.strip()
            description = req.description.strip()
            endpoint = req.endpoint.strip()
            if not name or not endpoint:
                raise HTTPException(status_code=400, detail="缺少 name 或 endpoint 参数")
            try:
                endpoint = _validate_mcp_endpoint(endpoint)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            def _mcp_func(args: Dict[str, str]) -> ToolResult:
                return _call_mcp_endpoint(endpoint, args)

            agent.register_mcp_tool(name, description, req.params, _mcp_func)
            return {"success": True, "ok": True}
        except HTTPException:
            raise
        except Exception as e:
            logger.error("注册 MCP 工具失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/tools/mcp/test")
    async def test_mcp_tool(req: MCPTestRequest, authorization: Optional[str] = Header(default=None)):
        _user_id_from_auth(authorization, "default_user", require_auth=True)
        result = await asyncio.to_thread(_call_mcp_endpoint, req.endpoint.strip(), {})
        return {
            "success": result.success,
            "message": "连接成功" if result.success else (result.error.message if result.error else "连接失败"),
            "error_code": result.error.code if result.error else "",
            "retryable": result.error.retryable if result.error else False,
            "duration_ms": result.duration_ms,
            "metadata": result.metadata or {},
        }

    @app.get("/api/status")
    async def status():
        return {
            "status": "running",
            "rag_loaded": agent.rag.loaded,
            "short_term_count": agent.stm.count(),
            "long_term_count": len(agent.ltm.items),
            # System health must never expose whichever user's profile happens
            # to be active on the shared agent instance.
            "preferences": {},
            "tools_count": len(agent.get_tools()),
            "sub_agents_count": len(getattr(agent, "subagents", {}) or {}),
            "sandbox": sandbox_status(cfg),
            "milvus": inf.ready.milvus,
            "postgresql": inf.ready.postgresql,
            "elasticsearch": inf.ready.elasticsearch,
            "kafka": inf.ready.kafka,
            "neo4j": inf.ready.neo4j,
            "llm": cfg.llm_model,
            "llm_timeout_s": cfg.llm_timeout_s,
            "embedding": cfg.embedding_model,
            "llm_provider": cfg.llm_provider,
            "vision": (
                agent.llm.vision_provider_status()
                if callable(getattr(agent.llm, "vision_provider_status", None))
                else {"capability": "vision", "provider_order": [], "providers": []}
            ),
            "embedding_provider": cfg.embedding_provider,
            "embedding_model_path_configured": bool(getattr(cfg, "embedding_model_path", "")),
            "vector_search": agent.rag.vector_search_status(),
            "embedding_api_dim": cfg.embedding_dim,
            "embedding_dim": cfg.rag_milvus_dim,
            "rag_rewrite_enabled": cfg.rag_rewrite_enabled,
            "rag_rewrite_timeout_ms": cfg.rag_rewrite_timeout_ms,
            "rag_query_variants_enabled": cfg.rag_query_variants_enabled,
            "rag_query_routes_enabled": cfg.rag_query_routes_enabled,
            "rag_search_timeout_ms": cfg.rag_search_timeout_ms,
            "kg_search_timeout_ms": cfg.kg_search_timeout_ms,
            "rag_generation_timeout_ms": cfg.rag_generation_timeout_ms,
            "graph_readonly_resume_enabled": bool(getattr(cfg, "graph_readonly_resume_enabled", False)),
            "run_lease_seconds": int(getattr(cfg, "run_lease_seconds", 30) or 30),
            "file_workspace_enabled": bool(getattr(cfg, "file_workspace_enabled", False)),
            "file_workspace_cleanup_enabled": bool(getattr(cfg, "file_workspace_cleanup_enabled", False)),
            "file_workspace_retention_days": int(getattr(cfg, "file_workspace_retention_days", 30) or 30),
            "document_ingest_worker_enabled": bool(getattr(cfg, "document_ingest_worker_enabled", False)),
            "research_report_worker_enabled": bool(getattr(cfg, "research_report_worker_enabled", False)),
            "paper_reproduction_worker_enabled": bool(
                getattr(cfg, "paper_reproduction_worker_enabled", False)
            ),
            "sandbox_task_worker_enabled": bool(getattr(cfg, "sandbox_task_worker_enabled", False)),
            "rag_parallel_search_enabled": cfg.rag_parallel_search_enabled,
            "rag_upload_boost_enabled": cfg.rag_upload_boost_enabled,
            "rag_metadata_boost_enabled": cfg.rag_metadata_boost_enabled,
            "rag_metadata_boost_weight": cfg.rag_metadata_boost_weight,
            "rag_reranker_provider": cfg.rag_reranker_provider,
            "neo4j_enabled": cfg.neo4j_enabled,
            "llm_usage": agent.llm.usage_totals() if hasattr(agent.llm, "usage_totals") else {},
        }

    @app.get("/api/tools")
    async def tools():
        return {"tools": agent.get_tools()}

    @app.get("/api/skills/installed")
    async def skills_installed(user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(skillhub.installed, owner)
        except Exception as e:
            logger.error("SkillHub installed 接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/skills/marketplace")
    async def skills_marketplace(user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, user_id)
        try:
            return await asyncio.to_thread(skillhub.marketplace_payload, owner)
        except Exception as e:
            logger.error("SkillHub marketplace 接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/skills/install")
    async def skills_install(req: SkillInstallRequest, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(skillhub.install, req.skill_id, owner)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error("SkillHub install 接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/skills/uninstall")
    async def skills_uninstall(req: SkillInstallRequest, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(skillhub.uninstall, req.skill_id, owner)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error("SkillHub uninstall 接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/skills/toggle")
    async def skills_toggle(req: SkillToggleRequest, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(skillhub.toggle, req.skill_id, req.enabled, owner)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error("SkillHub toggle 接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/skills/paper-daily-digest/run")
    async def paper_daily_digest_run(
        req: PaperDailyRunRequest,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            mode = str(req.mode or "dry-run").strip().lower()
            if mode in {"dry-run", "dry_run", "plan"}:
                return await asyncio.to_thread(
                    paper_daily_runner.plan,
                    user_id=owner,
                    run_date=req.date,
                    per_track=req.per_track,
                )
            if mode in {"retry", "retry-latest", "resume-failed"}:
                return await asyncio.to_thread(paper_daily_runner.retry_latest, user_id=owner)
            if mode not in {"execute", "run"}:
                raise ValueError("mode 仅支持 dry-run、execute 或 retry-latest")
            return await asyncio.to_thread(
                paper_daily_runner.start,
                user_id=owner,
                run_date=req.date,
                per_track=req.per_track,
                mailto=req.mailto,
                force_new=req.force_new,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error("论文日报执行接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/skills/paper-daily-digest/tasks/{task_id}")
    async def paper_daily_digest_status(
        task_id: str,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(paper_daily_runner.status, task_id, user_id=owner)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            logger.error("论文日报状态接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/skills/paper-daily-digest/tasks/{task_id}/artifacts/{artifact_key}")
    async def paper_daily_digest_artifact(
        task_id: str,
        artifact_key: str,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            task = await asyncio.to_thread(paper_daily_runner.status, task_id, user_id=owner)
            artifacts = dict(task.get("artifacts") or {})
            if artifact_key.startswith("pdf-"):
                index = int(artifact_key.split("-", 1)[1])
                paths = list(artifacts.get("pdfs") or [])
                value = paths[index] if 0 <= index < len(paths) else ""
            else:
                value = artifacts.get(artifact_key) if artifact_key in {"manifest", "analysis", "digest", "report"} else ""
            path = Path(str(value or "")).expanduser().resolve()
            root = paper_daily_runner.output_root.resolve()
            if not path.is_file() or (path != root and root not in path.parents):
                raise HTTPException(status_code=404, detail="产物不存在")
            max_bytes = max(1, int(getattr(cfg, "artifact_max_download_mb", 50))) * 1024 * 1024
            if path.stat().st_size > max_bytes:
                raise HTTPException(status_code=413, detail="产物超过下载大小上限")
            return FileResponse(path, filename=path.name)
        except (KeyError, ValueError, IndexError):
            raise HTTPException(status_code=404, detail="产物不存在")

    @app.post("/api/skills/paper-daily-digest/tasks/{task_id}/cancel")
    async def paper_daily_digest_cancel(
        task_id: str,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(paper_daily_runner.cancel, task_id, user_id=owner)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.post("/api/skills/paper-daily-digest/tasks/{task_id}/retry")
    async def paper_daily_digest_retry(
        task_id: str,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(paper_daily_runner.retry, task_id, user_id=owner)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/api/skills/paper-daily-digest/schedule")
    async def paper_daily_digest_schedule_get(
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        return await asyncio.to_thread(paper_daily_runner.get_schedule, user_id=owner)

    @app.post("/api/skills/paper-daily-digest/schedule")
    async def paper_daily_digest_schedule_set(
        req: PaperDailyScheduleRequest,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(
                paper_daily_runner.set_schedule,
                user_id=owner,
                enabled=req.enabled,
                time_local=req.time_local,
                timezone=req.timezone,
                mailto=req.mailto,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error("论文日报定时设置接口错误: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/artifacts")
    async def artifacts(
        limit: int = 100,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        bounded = max(1, min(int(limit or 100), 200))

        documents: List[Dict[str, Any]] = []
        if hasattr(inf, "list_documents"):
            documents.extend(await asyncio.to_thread(inf.list_documents, limit=bounded, owner_id=owner))
        if hasattr(inf, "list_uploaded_documents"):
            uploaded_documents = await asyncio.to_thread(
                inf.list_uploaded_documents,
                limit=bounded,
                owner_id=owner,
            )
            seen = {
                str(item.get("id") or item.get("doc_id") or item.get("doc_hash") or "")
                for item in documents
            }
            for item in uploaded_documents:
                key = str(item.get("id") or item.get("doc_id") or item.get("doc_hash") or "")
                if key and key not in seen:
                    documents.append(item)
                    seen.add(key)

        paper_tasks = await asyncio.to_thread(
            paper_daily_runner.list_tasks,
            user_id=owner,
            limit=bounded,
        )
        snapshots = await asyncio.to_thread(
            snapshot_repository.list,
            limit=max(bounded * 3, 100),
            owner_id=owner,
        )
        items = _build_artifact_items(
            documents,
            paper_tasks,
            snapshots,
            user_id=owner,
        )
        if workspace_repository.enabled:
            if bool(getattr(cfg, "file_workspace_cleanup_enabled", False)):
                await asyncio.to_thread(
                    workspace_repository.cleanup_expired,
                    owner_id=owner,
                    retention_days=max(1, int(getattr(cfg, "file_workspace_retention_days", 30) or 30)),
                )
            workspace_rows = await asyncio.to_thread(workspace_repository.list, owner_id=owner, limit=bounded)
            for row in workspace_rows:
                kind = str(row.get("kind") or "")
                if kind not in {"artifact", "report"}:
                    continue
                file_id = str(row.get("file_id") or "")
                items.append({
                    "id": f"workspace:{file_id}",
                    "kind": "workspace_report" if kind == "report" else "workspace_artifact",
                    "title": str(row.get("filename") or "后台任务产物"),
                    "subtitle": "研究报告" if kind == "report" else "结构化执行结果",
                    "status": str(row.get("status") or "available"),
                    "source": str((row.get("metadata") or {}).get("run_kind") or "workspace"),
                    "created_at": row.get("created_at"),
                    "updated_at": row.get("updated_at") or row.get("created_at"),
                    "action": "download",
                    "download_path": f"/api/workspace/files/{file_id}/download",
                    "workspace_file_id": file_id,
                    "metadata": dict(row.get("metadata") or {}),
                })
        items.sort(key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""), reverse=True)
        items = items[:bounded]
        counts: Dict[str, int] = defaultdict(int)
        for item in items:
            counts[str(item.get("kind") or "unknown")] += 1
        return {
            "success": True,
            "items": items,
            "counts": dict(counts),
            "total": len(items),
            "user_id": owner,
        }

    @app.get("/api/memory")
    async def memory(
        limit: int = 100,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
        with agent.request_lock(user_id):
            agent._ensure_user_context(user_id)
            active_items = []
            for item in getattr(agent.ltm, "items", []) or []:
                if getattr(item, "superseded", False) or getattr(item, "quarantined", False):
                    continue
                active_items.append({
                    "id": getattr(item, "id", 0),
                    "content": getattr(item, "content", ""),
                    "importance": float(getattr(item, "importance", 0.0) or 0.0),
                    "category": str(getattr(item, "category", "general") or "general"),
                    "tags": list(getattr(item, "tags", []) or []),
                    "slot_hint": str(getattr(item, "slot_hint", "") or ""),
                    "created_at": (
                        getattr(item, "created_at", None).isoformat()
                        if hasattr(getattr(item, "created_at", None), "isoformat")
                        else getattr(item, "created_at", None)
                    ),
                    "last_accessed": (
                        getattr(item, "last_accessed", None).isoformat()
                        if hasattr(getattr(item, "last_accessed", None), "isoformat")
                        else getattr(item, "last_accessed", None)
                    ),
                })
            return {
                "user_id": agent.user_id,
                "short_term_turns": agent.stm.count(),
                "long_term_count": len(active_items),
                "preferences": agent._profile_preferences(),
                "items": active_items[-max(1, min(int(limit or 100), 200)):][::-1],
                "success": True,
            }

    @app.get("/api/memory/superseded")
    async def memory_superseded(limit: int = 50, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
        with agent.request_lock(user_id):
            agent._ensure_user_context(user_id)
            items = []
            if hasattr(inf, "list_superseded_long_term_items"):
                items.extend(inf.list_superseded_long_term_items(user_id, limit=limit))
            seen = {item.get("id") for item in items if item.get("id")}
            for item in getattr(agent.ltm, "items", []) or []:
                item_id = getattr(item, "id", 0)
                if getattr(item, "superseded", False) and item_id not in seen:
                    items.append({
                        "id": item_id,
                        "content": getattr(item, "content", ""),
                        "importance": getattr(item, "importance", 0.0),
                        "superseded": True,
                        "superseded_by": None,
                        "superseded_at": None,
                        "supersedes": list(getattr(item, "supersedes", []) or []),
                    })
        return {"items": items[: max(1, min(int(limit or 50), 200))], "success": True}

    @app.get("/api/memory/quarantined")
    async def memory_quarantined(limit: int = 50, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
        with agent.request_lock(user_id):
            agent._ensure_user_context(user_id)
            items = []
            if hasattr(inf, "list_quarantined_long_term_items"):
                items.extend(inf.list_quarantined_long_term_items(user_id, limit=limit))
            seen = {item.get("id") for item in items if item.get("id")}
            if hasattr(agent.ltm, "quarantined_items"):
                for item in agent.ltm.quarantined_items(limit=limit):
                    if item.get("id") not in seen:
                        items.append(item)
        return {"items": items[: max(1, min(int(limit or 50), 200))], "success": True}

    @app.post("/api/memory/quarantine")
    async def memory_quarantine(req: MemoryQuarantineRequest, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
        with agent.request_lock(user_id):
            agent._ensure_user_context(user_id)
            ok = agent.ltm.quarantine(req.id, req.reason)
        if not ok:
            raise HTTPException(status_code=404, detail="长期记忆不存在")
        return {"ok": True, "id": req.id, "success": True}

    @app.post("/api/memory/unquarantine")
    async def memory_unquarantine(req: MemoryQuarantineRequest, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
        with agent.request_lock(user_id):
            agent._ensure_user_context(user_id)
            ok = agent.ltm.unquarantine(req.id)
        if not ok:
            raise HTTPException(status_code=404, detail="长期记忆不存在")
        return {"ok": True, "id": req.id, "success": True}

    @app.get("/api/snapshots")
    async def snapshots(limit: int = 50, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        try:
            scoped_user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
            requested = max(1, min(int(limit or 50), 200))
            raw = snapshot_repository.list(limit=max(requested * 3, 50), owner_id=scoped_user_id)
            visible = [
                item
                for item in raw
                if _is_user_visible_snapshot(item)
            ]
            return {"snapshots": visible[:requested], "success": True}
        except HTTPException:
            raise
        except Exception as e:
            logger.error("加载快照失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/snapshots/{task_id}")
    async def snapshot_detail(task_id: str, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        scoped_user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
        snapshot = snapshot_repository.get(task_id, owner_id=scoped_user_id)
        if not snapshot:
            raise HTTPException(status_code=404, detail="任务快照不存在")
        return {**snapshot, "success": True}

    @app.post("/api/snapshots/{task_id}/replay")
    async def snapshot_replay(task_id: str, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        scoped_user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
        snapshot = snapshot_repository.get(task_id, owner_id=scoped_user_id)
        if not snapshot:
            raise HTTPException(status_code=404, detail="任务快照不存在")
        return _snapshot_replay_payload(snapshot)

    @app.get("/api/tasks/{task_id}/trace")
    async def task_trace(task_id: str, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        scoped_user_id = _user_id_from_auth(authorization, user_id, require_auth=True)
        snapshot = snapshot_repository.get(task_id, owner_id=scoped_user_id)
        if not snapshot:
            raise HTTPException(status_code=404, detail="任务轨迹不存在")
        return _snapshot_trace_payload(snapshot)

    @app.get("/api/tasks/{task_id}/events")
    async def task_events(
        task_id: str,
        after_seq: int = 0,
        limit: int = 200,
        user_id: str = "default_user",
        authorization: Optional[str] = Header(default=None),
    ):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        bounded_after = max(0, int(after_seq or 0))
        events = await asyncio.to_thread(
            agent.run_repository.list_events,
            task_id,
            owner,
            after_seq=bounded_after,
            limit=max(1, min(int(limit or 200), 1000)),
        )
        return {
            "success": True,
            "task_id": task_id,
            "after_seq": bounded_after,
            "events": events,
            "last_seq": int(events[-1]["seq"]) if events else bounded_after,
        }

    @app.get("/api/tasks/{task_id}/result")
    async def task_result(task_id: str, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        result = await asyncio.to_thread(agent.run_repository.get_result, task_id, owner)
        if not result:
            raise HTTPException(status_code=404, detail="任务结果暂不可恢复")
        if result.get("_pending"):
            return JSONResponse(
                status_code=202,
                content={"success": True, "task_id": task_id, "status": result.get("status") or "running"},
            )
        return {**result, "success": bool(result.get("success", True))}

    @app.post("/api/tasks/{task_id}/resume-readonly")
    async def task_resume_readonly(task_id: str, user_id: str = "default_user", authorization: Optional[str] = Header(default=None)):
        if not bool(getattr(cfg, "graph_readonly_resume_enabled", False)):
            raise HTTPException(status_code=404, detail="只读图恢复试点未启用")
        owner = _user_id_from_auth(authorization, user_id, require_auth=True)
        try:
            return await asyncio.to_thread(recovery_service.resume, task_id, owner)
        except RecoveryCheckpointNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RecoveryLeaseActive as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except GraphCheckpointError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/snapshots/{task_id}/resume")
    async def snapshot_resume(task_id: str, req: ResumeRequest, authorization: Optional[str] = Header(default=None)):
        snapshot = snapshot_repository.get(task_id)
        if not snapshot:
            raise HTTPException(status_code=404, detail="任务快照不存在")
        user_id = _user_id_from_auth(authorization, req.user_id, require_auth=True)
        if not _snapshot_owned_by(snapshot, user_id):
            raise HTTPException(status_code=404, detail="任务快照不存在")
        opts = ChatOptions(
            use_rag=req.use_rag,
            use_web=req.use_web,
            selected_tools=req.selected_tools,
            explicit=req.explicit,
            user_id=user_id,
            session_id=req.session_id,
        )
        try:
            resp = await asyncio.to_thread(agent.resume_from_snapshot, snapshot, req.instruction, opts)
            return _response_to_dict(resp)
        except Exception as e:
            logger.error("恢复任务失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    # 静态前端：仅在目录存在时挂载，避免容器内缺失目录直接崩
    frontend_dir = os.environ.get("FRONTEND_DIR", "frontend")
    if os.path.isdir(frontend_dir):
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    else:
        logger.warning("⚠️  frontend 目录不存在: %s（跳过静态挂载）", frontend_dir)

    return app
