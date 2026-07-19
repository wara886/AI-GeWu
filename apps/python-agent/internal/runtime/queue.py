"""Small PostgreSQL-backed queue used by opt-in long-running skills."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, Optional


class PostgresRunQueue:
    def __init__(
        self,
        infrastructure: Any,
        *,
        kind: str,
        worker_count: int = 1,
        lease_seconds: int = 60,
        heartbeat_interval_seconds: Optional[float] = None,
    ):
        self.infrastructure = infrastructure
        self.kind = kind
        self.worker_count = max(1, int(worker_count or 1))
        self.lease_seconds = max(10, int(lease_seconds or 60))
        self.heartbeat_interval_seconds = max(
            0.05,
            float(heartbeat_interval_seconds)
            if heartbeat_interval_seconds is not None
            else min(20.0, self.lease_seconds / 3.0),
        )
        self._stop = threading.Event()
        self._workers: list[threading.Thread] = []
        self._handler: Optional[Callable[[Dict[str, Any]], str]] = None

    def enqueue(self, run_id: str, user_id: str, payload: Dict[str, Any]) -> None:
        self.infrastructure.enqueue_background_run(run_id, self.kind, user_id, payload)

    def cancel(self, run_id: str, user_id: str) -> bool:
        return bool(self.infrastructure.cancel_background_run(run_id, user_id, self.kind))

    def start(self, handler: Callable[[Dict[str, Any]], str]) -> None:
        self._handler = handler
        for index in range(self.worker_count):
            worker = threading.Thread(target=self._worker_loop, name=f"run-worker-{self.kind}-{index}", daemon=True)
            worker.start()
            self._workers.append(worker)

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            job = self.infrastructure.claim_background_run(self.kind, self.lease_seconds)
            if not job:
                self._stop.wait(0.25)
                continue
            run_id = str(job.get("run_id") or "")
            lease_owner = str(job.get("lease_owner") or "")
            heartbeat_stop = threading.Event()
            lease_lost = threading.Event()
            job["lease_lost_event"] = lease_lost
            heartbeat = threading.Thread(
                target=self._heartbeat_loop,
                args=(run_id, lease_owner, heartbeat_stop, lease_lost),
                name=f"run-heartbeat-{self.kind}",
                daemon=True,
            )
            heartbeat.start()
            try:
                status = self._handler(job) if self._handler else "failed"
                self.infrastructure.finish_background_run(
                    run_id,
                    self.kind,
                    str(status or "completed"),
                    lease_owner=lease_owner,
                )
            except Exception as exc:
                self.infrastructure.finish_background_run(
                    run_id,
                    self.kind,
                    "failed",
                    str(exc),
                    lease_owner=lease_owner,
                )
            finally:
                heartbeat_stop.set()
                heartbeat.join(timeout=max(0.2, self.heartbeat_interval_seconds * 2))

    def _heartbeat_loop(
        self,
        run_id: str,
        lease_owner: str,
        stop: threading.Event,
        lease_lost: threading.Event,
    ) -> None:
        while not stop.wait(self.heartbeat_interval_seconds):
            try:
                renewed = self.infrastructure.heartbeat_background_run(
                    run_id,
                    self.kind,
                    lease_owner,
                    self.lease_seconds,
                )
                if not renewed:
                    lease_lost.set()
                    return
            except Exception:
                lease_lost.set()
                return

    def shutdown(self) -> None:
        self._stop.set()
        for worker in self._workers:
            worker.join(timeout=2)
        self._workers.clear()
