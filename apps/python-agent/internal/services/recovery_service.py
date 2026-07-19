"""Application service for durable, read-only graph checkpoint recovery."""

from __future__ import annotations

import threading
import time
import weakref
from typing import Any, Dict


class RecoveryCheckpointNotFound(LookupError):
    pass


class RecoveryLeaseActive(RuntimeError):
    pass


class _RecoveryRecorder:
    def __init__(self, repository: Any, task_id: str, owner_id: str, last_seq: int):
        self.repository = repository
        self.task_id = task_id
        self.owner_id = owner_id
        self.seq = max(0, int(last_seq or 0))
        self.latest_checkpoint: Dict[str, Any] = {}
        self._lock = threading.RLock()

    def event(self, name: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            self.seq += 1
            event = {**dict(payload or {}), "event": str(name or "unknown"), "ts": time.time()}
            self.repository.append_event(self.task_id, self.seq, event)

    def checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        with self._lock:
            self.latest_checkpoint = dict(checkpoint or {})
            self.repository.write_checkpoint(
                self.task_id,
                self.owner_id,
                self.latest_checkpoint,
            )


class ReadOnlyRecoveryService:
    """Resume one owner-scoped graph and expose it through the durable run APIs."""

    def __init__(self, agent: Any, repository: Any):
        self.agent = agent
        self.repository = repository
        self._locks: weakref.WeakValueDictionary[str, threading.RLock] = weakref.WeakValueDictionary()
        self._locks_guard = threading.RLock()

    def resume(self, task_id: str, owner_id: str) -> Dict[str, Any]:
        task = str(task_id or "").strip()
        owner = str(owner_id or "default_user")
        with self._task_lock(task, owner):
            existing = self.repository.get_result(task, owner)
            if isinstance(existing, dict) and not existing.get("_pending"):
                return existing

            checkpoint = self.repository.get_checkpoint(task, owner)
            if not checkpoint:
                raise RecoveryCheckpointNotFound("只读图 checkpoint 不存在")

            lease_lost = threading.Event()
            if not self.repository.claim_recovery(task, owner, lease_lost.set):
                existing = self.repository.get_result(task, owner)
                if isinstance(existing, dict) and not existing.get("_pending"):
                    return existing
                raise RecoveryLeaseActive("原任务仍持有有效租约，暂不允许恢复")

            claimed = True
            try:
                recorder = _RecoveryRecorder(
                    self.repository,
                    task,
                    owner,
                    self.repository.last_event_seq(task, owner),
                )
                recorder.event("phase", {"phase": "executing", "name": "恢复只读任务"})
                execution = self.agent.resume_read_only_checkpoint(
                    checkpoint,
                    owner,
                    on_event=recorder.event,
                    on_checkpoint=recorder.checkpoint,
                    cancel_event=lease_lost,
                )
                failed = bool(execution.errors)
                if execution.interrupted:
                    status, phase = "cancelled", "cancelled"
                elif failed or not execution.completed:
                    status, phase = "failed", "failed"
                else:
                    status, phase = "completed", "done"
                response = self._response(task, status, execution)
                terminal_name = "complete" if response["success"] else ("cancel" if status == "cancelled" else "fail")
                terminal_event = {
                    "event": terminal_name,
                    "ts": time.time(),
                    "status": status,
                    "errors": dict(execution.errors or {}),
                }
                final_checkpoint = recorder.latest_checkpoint or dict(checkpoint)
                snapshot = {
                    "task_id": task,
                    "user_id": owner,
                    "query": response["query"],
                    "mode": response["mode"],
                    "status": status,
                    "phase": phase,
                    "updated_at": time.time(),
                    "graph": execution.graph,
                    "graph_checkpoint": final_checkpoint,
                    "response": response,
                    "recovery": {"strategy": "read_only_checkpoint", "event_seq": recorder.seq + 1},
                }
                if not self.repository.finalize_recovery(
                    task,
                    owner,
                    snapshot,
                    final_checkpoint,
                    recorder.seq + 1,
                    terminal_event,
                ):
                    raise RecoveryCheckpointNotFound("只读图任务不存在或租约已失效")
                claimed = False
                return response
            finally:
                if claimed:
                    self.repository.release_recovery(task, owner)

    def _task_lock(self, task_id: str, owner_id: str) -> threading.RLock:
        key = f"{owner_id}:{task_id}"
        with self._locks_guard:
            return self._locks.setdefault(key, threading.RLock())

    @staticmethod
    def _response(task_id: str, status: str, execution: Any) -> Dict[str, Any]:
        success = bool(execution.completed and not execution.interrupted and not execution.errors)
        query = ""
        mode = "tool"
        for node in execution.graph.get("nodes") or []:
            if str(node.get("executor") or "") == "rag_search":
                mode = "rag"
                query = str((node.get("params") or {}).get("query") or query)
        if success:
            answer = str((execution.observations or ["任务已恢复完成。"])[-1])
        else:
            error_text = "；".join(str(item) for item in (execution.errors or {}).values())
            answer = f"任务恢复失败：{error_text or status}"
        task = {
            "task_id": task_id,
            "status": status,
            "phase": "done" if success else status,
            "graph": execution.graph,
            "recovered": True,
            "resume_strategy": "read_only_checkpoint",
        }
        return {
            "success": success,
            "task_id": task_id,
            "status": status,
            "query": query,
            "answer": answer,
            "mode": mode,
            "steps": [],
            "tool_call": None,
            "search_results": [],
            "rag_diagnostics": {"recovery": "read_only_checkpoint"},
            "task": task,
            "observations": list(execution.observations or []),
            "errors": dict(execution.errors or {}),
            "graph": execution.graph,
            "extracted_info": "",
            "short_term_count": 0,
            "long_term_count": 0,
            "preferences": {},
            "conversation_summary": "",
            "conversation_compressed": False,
            "intent_result": {},
            "skill_traces": [],
            "usage": {},
            "interrupted": bool(execution.interrupted),
        }
