#!/usr/bin/env python3
"""Smoke-test precise cancellation and owner-scoped task results."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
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
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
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


def _authenticate(base_url: str, label: str) -> Tuple[str, str]:
    username = f"cancel_smoke_{label}_{uuid.uuid4().hex[:8]}"
    credentials = {"username": username, "password": "CancelSmoke!2026"}
    code, response = _request_json(base_url, "POST", "/api/auth/register", payload=credentials)
    _require(code == 200, f"registration failed: {response}")
    return str(response.get("token") or ""), str(response.get("user_id") or "")


def run(base_url: str) -> Dict[str, Any]:
    owner_token, owner_id = _authenticate(base_url, "owner")
    foreign_token, _foreign_id = _authenticate(base_url, "foreign")
    task_payload = {
        "message": "执行命令: python -c \"exec('import time\\ntime.sleep(2)')\"",
        "selected_tools": ["exec_command"],
        "explicit": True,
        "user_id": owner_id,
    }
    state: Dict[str, Any] = {}
    started = time.monotonic()
    ready = threading.Event()

    def stream_task() -> None:
        req = request.Request(
            _url(base_url, "/api/chat/stream"),
            data=json.dumps(task_payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Accept": "text/event-stream",
                "Content-Type": "application/json",
                "Authorization": f"Bearer {owner_token}",
            },
            method="POST",
        )
        with request.urlopen(req, timeout=20) as response:
            state["header_task_id"] = response.headers.get("X-Task-ID", "")
            event_name = "message"
            data_lines = []
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\n")
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_lines.append(line.split(":", 1)[1].strip())
                elif not line and data_lines:
                    payload = json.loads("\n".join(data_lines))
                    data_lines = []
                    if event_name == "start":
                        state["task_id"] = payload.get("task_id", "")
                        ready.set()
                    elif event_name == "final":
                        state["final"] = payload
                    elif event_name == "done":
                        return

    stream = threading.Thread(target=stream_task, daemon=True)
    stream.start()
    _require(ready.wait(5), "stream did not expose a task id")
    task_id = str(state.get("task_id") or "")
    _require(task_id and task_id == state.get("header_task_id"), "stream task id is unstable")
    time.sleep(0.25)

    foreign_code, foreign_cancel = _request_json(
        base_url, "POST", f"/api/chat/cancel?task_id={task_id}", token=foreign_token,
    )
    owner_code, owner_cancel = _request_json(
        base_url, "POST", f"/api/chat/cancel?task_id={task_id}", token=owner_token,
    )
    repeat_code, repeat_cancel = _request_json(
        base_url, "POST", f"/api/chat/cancel?task_id={task_id}", token=owner_token,
    )
    stream.join(12)
    _require(not stream.is_alive(), "stream did not settle after cancellation")

    result_code, result = _request_json(base_url, "GET", f"/api/tasks/{task_id}/result", token=owner_token)
    events_code, events = _request_json(base_url, "GET", f"/api/tasks/{task_id}/events", token=owner_token)
    foreign_result_code, _ = _request_json(base_url, "GET", f"/api/tasks/{task_id}/result", token=foreign_token)
    result_task = result.get("task") or {}
    event_names = [str(item.get("event") or "") for item in events.get("events") or []]
    checks = {
        "foreign_cancel_isolated": foreign_code == 200 and foreign_cancel.get("cancelled_count") == 0,
        "owner_cancelled_exact_task": owner_code == 200 and owner_cancel.get("cancelled_count") == 1,
        "repeat_cancel_idempotent": repeat_code == 200 and repeat_cancel.get("cancelled_count") == 0,
        "terminal_cancelled": result_code == 200 and result_task.get("status") == "cancelled" and result.get("success") is False,
        "single_cancel_event": events_code == 200 and event_names.count("cancel") == 1 and "complete" not in event_names,
        "result_owner_isolated": foreign_result_code == 404,
    }
    _require(all(checks.values()), f"cancellation checks failed: {checks}")
    cleanup = []
    for token in (owner_token, foreign_token):
        code, payload = _request_json(base_url, "DELETE", "/api/auth/me", token=token)
        cleanup.append(code == 200 and payload.get("deleted") is True)
    _require(all(cleanup), "temporary cancellation tenants were not cleaned")
    return {
        "status": "passed",
        "duration_ms": int((time.monotonic() - started) * 1000),
        "task_id": task_id,
        "result_status": result_task.get("status"),
        "events": event_names,
        "checks": checks,
        "temporary_tenants_cleaned": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    try:
        result = run(args.base_url)
    except (AssertionError, OSError, TimeoutError, ValueError, error.URLError) as exc:
        print(f"CANCEL_SMOKE_FAIL {exc}", file=sys.stderr)
        return 1
    print("CANCEL_SMOKE_OK " + json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
