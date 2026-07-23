#!/usr/bin/env python3
"""End-to-end smoke checks for the local demo client and API surface."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from typing import Any, Dict, Iterable, List, Tuple
from urllib import error, request


DEFAULT_BASE_URL = "http://127.0.0.1:8080"
ANONYMOUS_SESSION = "client_smoke_" + uuid.uuid4().hex


def _url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def _request_json(
    base_url: str,
    method: str,
    path: str,
    *,
    payload: Dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, Any]]:
    body = None
    headers = {"Accept": "application/json", "X-Anonymous-Session": ANONYMOUS_SESSION}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = request.Request(_url(base_url, path), data=body, headers=headers, method=method)
    with request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw or "{}")


def _request_text(base_url: str, path: str, *, timeout: float = 10.0) -> Tuple[int, str]:
    req = request.Request(_url(base_url, path), headers={"Accept": "text/html"})
    with request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _stream_sse(
    base_url: str,
    path: str,
    payload: Dict[str, Any],
    *,
    timeout: float = 20.0,
) -> List[Tuple[str, Dict[str, Any]]]:
    req = request.Request(
        _url(base_url, path),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "X-Anonymous-Session": ANONYMOUS_SESSION,
        },
        method="POST",
    )
    started = time.monotonic()
    events: List[Tuple[str, Dict[str, Any]]] = []
    current_event = "message"
    current_data: List[str] = []

    with request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            if time.monotonic() - started > timeout:
                raise TimeoutError("SSE stream timed out")
            line = raw_line.decode("utf-8", errors="replace").rstrip("\n")
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                current_data.append(line.split(":", 1)[1].strip())
            elif line == "":
                if current_data:
                    data_raw = "\n".join(current_data)
                    try:
                        data = json.loads(data_raw)
                    except json.JSONDecodeError:
                        data = {"raw": data_raw}
                    events.append((current_event, data))
                    if current_event == "done":
                        break
                current_event = "message"
                current_data = []
    return events


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _require_events(events: Iterable[Tuple[str, Dict[str, Any]]], names: Iterable[str]) -> None:
    observed = [name for name, _payload in events]
    missing = [name for name in names if name not in observed]
    _assert(not missing, f"SSE missing events: {missing}; observed={observed}")


def run(base_url: str) -> None:
    status_code, health = _request_json(base_url, "GET", "/health")
    _assert(status_code == 200 and health.get("status") == "ok", "health endpoint failed")

    ready_code, ready_text = _request_text(base_url, "/readyz")
    _assert(ready_code == 200 and ready_text.strip() == "ready", "readiness endpoint failed")

    status_code, html = _request_text(base_url, "/")
    _assert(status_code == 200, "frontend did not load")
    for marker in ("技术知识库", "handleSendBtn", "streamChat", "ragToggle", "uploadZone"):
        _assert(marker in html, f"frontend missing marker: {marker}")

    status_code, status = _request_json(base_url, "GET", "/api/status")
    _assert(status_code == 200 and status.get("status") == "running", "status endpoint failed")
    _assert("sandbox" in status, "status endpoint missing sandbox info")

    status_code, sandbox = _request_json(base_url, "GET", "/api/sandbox/status")
    _assert(status_code == 200 and sandbox.get("success") is True, "sandbox status failed")

    status_code, tools = _request_json(base_url, "GET", "/api/tools")
    tool_names = {tool.get("name") for tool in tools.get("tools", [])}
    _assert({"get_time", "exec_command"}.issubset(tool_names), f"missing core tools: {tool_names}")

    status_code, skills = _request_json(base_url, "GET", "/api/skills/marketplace")
    _assert(status_code == 200 and skills.get("success") is True, "SkillHub marketplace failed")

    # A no-op cancel must not poison the next request.
    status_code, cancel = _request_json(
        base_url,
        "POST",
        "/api/chat/cancel",
        payload={"user_id": "client_smoke"},
    )
    _assert(status_code == 200 and cancel.get("success") is True, "pre-chat cancel endpoint failed")

    chat_payload = {
        "message": "执行命令: echo client-smoke-ok",
        "selected_tools": ["exec_command"],
        "explicit": True,
        "user_id": "client_smoke",
    }
    status_code, chat = _request_json(base_url, "POST", "/api/chat", payload=chat_payload, timeout=15)
    _assert(status_code == 200 and chat.get("success") is True, "chat endpoint failed")
    _assert(chat.get("mode") == "tool", f"expected tool mode, got {chat.get('mode')}")
    _assert((chat.get("tool_call") or {}).get("tool_name") == "exec_command", "chat did not call exec_command")
    _assert("client-smoke-ok" in (chat.get("answer") or ""), "sandbox command output missing")

    events = _stream_sse(base_url, "/api/chat/stream", chat_payload, timeout=20)
    _require_events(events, ("start", "stage", "route", "tool_call", "token", "delta", "final", "done"))

    status_code, docs = _request_json(base_url, "GET", "/api/documents?limit=1")
    _assert(status_code == 200 and docs.get("success") is True, "documents endpoint failed")
    _assert(isinstance(docs.get("documents"), list), "documents endpoint returned invalid shape")

    status_code, cancel = _request_json(
        base_url,
        "POST",
        "/api/chat/cancel",
        payload={"user_id": "client_smoke"},
    )
    _assert(status_code == 200 and cancel.get("success") is True, "cancel endpoint failed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test the local AGI-saber demo client.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()
    try:
        run(args.base_url)
    except (AssertionError, TimeoutError, error.URLError, error.HTTPError, OSError) as exc:
        print(f"CLIENT_SMOKE_FAIL {exc}", file=sys.stderr)
        return 1
    print(f"CLIENT_SMOKE_OK {args.base_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
