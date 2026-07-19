#!/usr/bin/env python3
"""Run an isolated, real-tool read-only graph recovery pilot.

The script seeds a temporary checkpoint directly into the additive run tables,
calls the opt-in HTTP endpoint, verifies that only the pending RAG node ran,
and removes the temporary run afterward. It never writes a document or runs a
shell tool.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib import error, request

from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(APP_ROOT / ".env", override=False)
os.environ.setdefault("AGI_RUN_SHADOW_WRITE", "true")
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from config.config import default_config
from internal.agent.agent import UnifiedAgent
from internal.infra.infra import Infrastructure
from internal.runtime import (
    GraphCallResult,
    GraphNode,
    GraphRuntime,
    NodeStatus,
    TaskGraph,
    node_input_hash,
    result_receipt,
    tool_executor_version,
)


def _url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def _json_request(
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


def _authenticate(base_url: str) -> Tuple[str, str, str]:
    username = f"readonly_pilot_{uuid.uuid4().hex[:8]}"
    credentials = {"username": username, "password": "ReadOnlyPilot!2026"}
    code, response = _json_request(base_url, "POST", "/api/auth/register", payload=credentials)
    if code != 200 or not response.get("token"):
        raise RuntimeError(f"pilot user registration failed: {code} {response}")
    return str(response["token"]), str(response["user_id"]), username


def run(base_url: str) -> Dict[str, Any]:
    token, owner_id, username = _authenticate(base_url)
    foreign_token, _foreign_id, _foreign_username = _authenticate(base_url)
    cfg = default_config()
    if not bool(getattr(cfg, "run_shadow_write_enabled", False)):
        raise RuntimeError("AGI_RUN_SHADOW_WRITE must be enabled for the pilot")
    infrastructure = Infrastructure(cfg)
    agent = UnifiedAgent(cfg, infrastructure)
    task_id = f"readonly_pilot_{uuid.uuid4().hex}"
    started = time.monotonic()
    try:
        tools = agent.tool_executor._tool_map
        executor_names = ["list_documents", "rag_search"]
        version = tool_executor_version(tools, executor_names)
        done = GraphNode(
            "documents",
            "已完成文档列表",
            "list_documents",
            status=NodeStatus.DONE,
            result="seeded-document-list",
            attempt_count=1,
            receipt=result_receipt("seeded-document-list"),
        )
        pending = GraphNode(
            "rag",
            "检索知识库",
            "rag_search",
            params={"query": "容器化部署入门"},
            depends_on=["documents"],
        )
        done.input_hash = node_input_hash(done, {}, version)
        graph = TaskGraph([done, pending])
        checkpoint = GraphRuntime(
            graph,
            lambda *_: GraphCallResult(True, payload="unused"),
            executor_version=version,
        ).checkpoint()
        agent.run_repository.begin(
            {"task_id": task_id, "status": "running", "phase": "executing"},
            owner_id,
        )
        agent.run_repository.write_checkpoint(task_id, owner_id, checkpoint)

        active_code, _active_response = _json_request(
            base_url,
            "POST",
            f"/api/tasks/{task_id}/resume-readonly",
            token=token,
            timeout=10,
        )
        agent.run_repository.stop_heartbeat(task_id)
        if infrastructure._pg:
            with infrastructure._pg.cursor() as cur:
                cur.execute(
                    """UPDATE agent_runs
                       SET lease_expires_at = NOW() - INTERVAL '1 second',
                           updated_at = NOW() - INTERVAL '1 minute'
                       WHERE run_id = %s AND user_id = %s""",
                    (task_id, owner_id),
                )

        code, response = _json_request(
            base_url,
            "POST",
            f"/api/tasks/{task_id}/resume-readonly",
            token=token,
            timeout=60,
        )
        stale_terminal_write = infrastructure.shadow_write_run(
            {
                "task_id": task_id,
                "status": "failed",
                "phase": "failed",
                "response": {"success": False, "answer": "stale worker overwrite"},
            },
            owner_id,
            agent.run_repository.worker_id,
        )
        infrastructure.append_run_event(
            task_id,
            999,
            {"event": "fail", "error": "stale worker event"},
            agent.run_repository.worker_id,
            30,
        )
        foreign_code, _ = _json_request(
            base_url,
            "POST",
            f"/api/tasks/{task_id}/resume-readonly",
            token=foreign_token,
            timeout=10,
        )
        events_code, events_response = _json_request(
            base_url,
            "GET",
            f"/api/tasks/{task_id}/events?after_seq=0&limit=200",
            token=token,
        )
        result_code, persisted_result = _json_request(
            base_url,
            "GET",
            f"/api/tasks/{task_id}/result",
            token=token,
        )
        foreign_result_code, _ = _json_request(
            base_url,
            "GET",
            f"/api/tasks/{task_id}/result",
            token=foreign_token,
        )
        repeated_code, repeated_response = _json_request(
            base_url,
            "POST",
            f"/api/tasks/{task_id}/resume-readonly",
            token=token,
            timeout=10,
        )
        repeated_events_code, repeated_events_response = _json_request(
            base_url,
            "GET",
            f"/api/tasks/{task_id}/events?after_seq=0&limit=200",
            token=token,
        )
        persisted_checkpoint = agent.run_repository.get_checkpoint(task_id, owner_id) or {}
        nodes = {str(item.get("id")): item for item in response.get("graph", {}).get("nodes", [])}
        observations = [str(item) for item in response.get("observations") or []]
        event_rows = list(events_response.get("events") or [])
        event_names = [str(item.get("event") or "") for item in event_rows]
        event_sequences = [int(item.get("seq") or 0) for item in event_rows]
        persisted_nodes = {
            str(item.get("id")): item
            for item in (persisted_checkpoint.get("graph") or {}).get("nodes", [])
        }
        checks = {
            "active_lease_rejected": active_code == 409,
            "stale_worker_rejected": (
                stale_terminal_write is False
                and 999 not in event_sequences
            ),
            "http_completed": code == 200 and response.get("success") is True,
            "done_node_not_replayed": nodes.get("documents", {}).get("attempt_count") == 1,
            "pending_rag_completed_once": nodes.get("rag", {}).get("status") == "done" and nodes.get("rag", {}).get("attempt_count") == 1,
            "rag_observation_returned": any("知识库" in item or "容器化" in item for item in observations),
            "foreign_owner_isolated": foreign_code == 404,
            "foreign_result_isolated": foreign_result_code == 404,
            "no_side_effect_executor": all(
                str(item.get("executor")) in {"list_documents", "rag_search"}
                for item in response.get("graph", {}).get("nodes", [])
            ),
            "events_persisted_in_order": (
                events_code == 200
                and event_sequences == list(range(1, len(event_sequences) + 1))
                and "graph_ready" in event_names
                and "node_done" in event_names
                and event_names[-1:] == ["complete"]
            ),
            "result_persisted": (
                result_code == 200
                and persisted_result.get("success") is True
                and bool(persisted_result.get("answer"))
            ),
            "final_checkpoint_persisted": (
                persisted_nodes.get("rag", {}).get("status") == "done"
                and persisted_nodes.get("rag", {}).get("attempt_count") == 1
            ),
            "repeat_resume_idempotent": (
                repeated_code == 200
                and repeated_response == persisted_result
                and repeated_events_code == 200
                and len(repeated_events_response.get("events") or []) == len(event_rows)
            ),
        }
        if not all(checks.values()):
            raise AssertionError(f"read-only RAG pilot failed: {checks}; response={response}")
        return {
            "status": "passed",
            "username": username,
            "task_id": task_id,
            "checkpoint_version": checkpoint.get("checkpoint_version"),
            "executor_version": version,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "observations_count": len(observations),
            "event_names": event_names,
            "checks": checks,
        }
    finally:
        try:
            if infrastructure._pg:
                with infrastructure._pg.cursor() as cur:
                    cur.execute("DELETE FROM agent_runs WHERE run_id = %s", (task_id,))
        finally:
            infrastructure.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    args = parser.parse_args()
    try:
        result = run(args.base_url)
    except (AssertionError, OSError, RuntimeError, TimeoutError, ValueError, error.URLError) as exc:
        print(f"READONLY_RAG_PILOT_FAIL {exc}", file=sys.stderr)
        return 1
    print("READONLY_RAG_PILOT_OK " + json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
