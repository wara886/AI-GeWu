#!/usr/bin/env python3
"""Smoke-test task trace ownership, replay, failure, and safe resume."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib import error, request


def _url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def _request_json(
    base_url: str,
    method: str,
    path: str,
    *,
    payload: Dict[str, Any] | None = None,
    token: str = "",
    timeout: float = 30.0,
) -> Tuple[int, Dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = request.Request(_url(base_url, path), data=body, headers=headers, method=method)
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8") or "{}")
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(raw or "{}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _authenticate(base_url: str, username: str, password: str) -> Tuple[str, str]:
    credentials = {"username": username, "password": password}
    code, response = _request_json(base_url, "POST", "/api/auth/register", payload=credentials)
    token = str(response.get("token") or "")
    user_id = str(response.get("user_id") or "")
    _require(code == 200 and token and user_id, f"authentication failed for {username}")
    return token, user_id


def run(base_url: str) -> Dict[str, Any]:
    suffix = uuid.uuid4().hex[:8]
    token_a, user_a = _authenticate(base_url, f"trace_smoke_a_{suffix}", "TraceSmoke!2026")
    token_b, user_b = _authenticate(base_url, f"trace_smoke_b_{suffix}", "TraceSmoke!2026")
    started = time.monotonic()

    _code, success = _request_json(base_url, "POST", "/api/chat", payload={
        "message": "执行命令: echo trace-a3-ok",
        "selected_tools": ["exec_command"],
        "explicit": True,
        "user_id": user_a,
    }, token=token_a)
    success_task = str((success.get("task") or {}).get("task_id") or "")
    _require(success.get("success") is True and success_task, "successful task did not return a task id")

    code, trace = _request_json(base_url, "GET", f"/api/tasks/{success_task}/trace?user_id={user_a}", token=token_a)
    _require(code == 200 and trace.get("status") == "completed", "completed task trace is invalid")
    _require(trace.get("user_id") == user_a, "trace owner is missing or incorrect")
    _require((trace.get("tool_call") or {}).get("success") is True, "successful tool result missing from trace")
    _require(len(trace.get("timeline") or []) >= 3, "completed task timeline is incomplete")

    foreign_code, _foreign = _request_json(base_url, "GET", f"/api/tasks/{success_task}/trace?user_id={user_b}", token=token_b)
    _require(foreign_code == 404, "another user can read the task trace")

    replay_code, replay = _request_json(
        base_url,
        "POST",
        f"/api/snapshots/{success_task}/replay?user_id={user_a}",
        token=token_a,
    )
    _require(replay_code == 200 and len(replay.get("timeline") or []) >= 3, "task replay failed")

    resume_code, resumed = _request_json(
        base_url,
        "POST",
        f"/api/snapshots/{success_task}/resume",
        payload={
            "instruction": "只查看状态，不要重新调用工具",
            "selected_tools": ["exec_command"],
            "explicit": True,
            "user_id": user_a,
        },
        token=token_a,
    )
    resume_answer = resumed.get("answer") or ""
    _require(resume_code == 200 and "未重新调用" in resume_answer, "status-only resume failed")
    _require(resumed.get("tool_call") is None, "status-only resume executed a tool")
    _require("trace-a3-ok" not in (resumed.get("answer") or ""), "status-only resume repeated tool output")

    _code, failed = _request_json(base_url, "POST", "/api/chat", payload={
        "message": "执行命令: rm -rf /tmp/trace-a3-blocked",
        "selected_tools": ["exec_command"],
        "explicit": True,
        "user_id": user_a,
    }, token=token_a)
    failed_task = str((failed.get("task") or {}).get("task_id") or "")
    _require(failed.get("success") is False and failed_task, "blocked command did not produce a failed task")
    _code, failed_trace = _request_json(base_url, "GET", f"/api/tasks/{failed_task}/trace?user_id={user_a}", token=token_a)
    _require(failed_trace.get("status") == "failed", "failed task trace lost its status")
    _require((failed_trace.get("tool_call") or {}).get("success") is False, "failed tool result missing from trace")
    _require(bool(failed_trace.get("error")), "failed task trace lost its error")

    _code, listed = _request_json(base_url, "GET", f"/api/snapshots?limit=10&user_id={user_a}", token=token_a)
    listed_ids = {item.get("task_id") for item in listed.get("snapshots") or []}
    _require({success_task, failed_task}.issubset(listed_ids), "owned tasks missing from snapshot list")
    _require(all((item.get("state") or {}).get("user_id") == user_a for item in listed.get("snapshots") or []), "snapshot list contains another user")

    _code, foreign_list = _request_json(base_url, "GET", f"/api/snapshots?limit=10&user_id={user_b}", token=token_b)
    foreign_ids = {item.get("task_id") for item in foreign_list.get("snapshots") or []}
    _require(success_task not in foreign_ids and failed_task not in foreign_ids, "tasks leaked through snapshot list")

    cleanup = []
    for token in (token_a, token_b):
        code, payload = _request_json(base_url, "DELETE", "/api/auth/me", token=token)
        cleanup.append(code == 200 and payload.get("deleted") is True)
    _require(all(cleanup), "temporary trace tenants were not cleaned")

    return {
        "status": "passed",
        "duration_ms": int((time.monotonic() - started) * 1000),
        "success_task": success_task,
        "failed_task": failed_task,
        "completed_timeline_events": len(trace.get("timeline") or []),
        "failed_timeline_events": len(failed_trace.get("timeline") or []),
        "ownership_isolated": True,
        "status_only_resume": True,
        "temporary_tenants_cleaned": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="results/trace_recovery_smoke.json")
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = (Path(__file__).resolve().parents[1] / output).resolve()
    try:
        result = run(args.base_url)
    except (AssertionError, error.URLError, OSError, TimeoutError, ValueError) as exc:
        print(f"TRACE_RECOVERY_FAIL {exc}", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRACE_RECOVERY_OK " + json.dumps(result, ensure_ascii=False, sort_keys=True))
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
