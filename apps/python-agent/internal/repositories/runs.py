"""Shadow persistence boundary for durable Agent runs."""

from __future__ import annotations

import json
import os
import threading
import uuid
from typing import Any, Callable, Dict, Optional, Protocol

from internal.security.persistence import sanitize_persisted_value


class RunRepository(Protocol):
    def begin(
        self,
        snapshot: Dict[str, Any],
        owner_id: str,
        on_lease_lost: Optional[Callable[[], None]] = None,
    ) -> None:
        ...

    def append_event(self, run_id: str, seq: int, event: Dict[str, Any]) -> None:
        ...

    def write_checkpoint(self, run_id: str, owner_id: str, checkpoint: Dict[str, Any]) -> None:
        ...

    def get_checkpoint(self, run_id: str, owner_id: str) -> Optional[Dict[str, Any]]:
        ...

    def last_event_seq(self, run_id: str, owner_id: str) -> int:
        ...

    def finalize_recovery(
        self,
        run_id: str,
        owner_id: str,
        snapshot: Dict[str, Any],
        checkpoint: Dict[str, Any],
        terminal_seq: int,
        terminal_event: Dict[str, Any],
    ) -> bool:
        ...

    def claim_recovery(
        self,
        run_id: str,
        owner_id: str,
        on_lease_lost: Optional[Callable[[], None]] = None,
    ) -> bool:
        ...

    def release_recovery(self, run_id: str, owner_id: str) -> None:
        ...

    def shadow_write(self, snapshot: Dict[str, Any], owner_id: str) -> None:
        ...


class InfrastructureRunRepository:
    """Adapter that writes a terminal runtime snapshot to additive tables."""

    def __init__(
        self,
        infrastructure: Any,
        enabled: bool = False,
        *,
        lease_seconds: int = 30,
        heartbeat_interval_seconds: int = 5,
        worker_id: str = "",
    ):
        self.infrastructure = infrastructure
        self.enabled = bool(enabled)
        self.lease_seconds = max(10, int(lease_seconds or 30))
        self.heartbeat_interval_seconds = max(
            1,
            min(int(heartbeat_interval_seconds or 5), max(1, self.lease_seconds // 3)),
        )
        self.worker_id = str(worker_id or f"agent-{os.getpid()}-{uuid.uuid4().hex[:12]}")
        self._heartbeat_lock = threading.RLock()
        self._heartbeats: Dict[str, tuple[threading.Event, threading.Thread]] = {}

    def shadow_write(self, snapshot: Dict[str, Any], owner_id: str) -> None:
        if not self.enabled:
            return
        writer = getattr(self.infrastructure, "shadow_write_run", None)
        if not callable(writer):
            return
        run_id = str(snapshot.get("task_id") or "")
        self.stop_heartbeat(run_id)
        return writer(
            sanitize_persisted_value(snapshot),
            owner_id or "default_user",
            self.worker_id,
        )

    def begin(
        self,
        snapshot: Dict[str, Any],
        owner_id: str,
        on_lease_lost: Optional[Callable[[], None]] = None,
    ) -> None:
        if not self.enabled:
            return
        writer = getattr(self.infrastructure, "begin_shadow_run", None)
        if callable(writer):
            acquired = bool(writer(
                sanitize_persisted_value(snapshot),
                owner_id or "default_user",
                self.worker_id,
                self.lease_seconds,
            ))
            if acquired:
                self._start_heartbeat(
                    str(snapshot.get("task_id") or ""),
                    owner_id or "default_user",
                    on_lease_lost,
                )

    def append_event(self, run_id: str, seq: int, event: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        writer = getattr(self.infrastructure, "append_run_event", None)
        if callable(writer):
            writer(
                run_id,
                seq,
                sanitize_persisted_value(event),
                self.worker_id,
                self.lease_seconds,
            )

    def write_checkpoint(self, run_id: str, owner_id: str, checkpoint: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        writer = getattr(self.infrastructure, "write_run_checkpoint", None)
        if callable(writer):
            writer(
                run_id,
                owner_id or "default_user",
                sanitize_persisted_value(checkpoint),
                self.worker_id,
                self.lease_seconds,
            )

    def get_checkpoint(self, run_id: str, owner_id: str):
        reader = getattr(self.infrastructure, "get_run_checkpoint", None)
        return reader(run_id, owner_id or "default_user") if callable(reader) else None

    def last_event_seq(self, run_id: str, owner_id: str) -> int:
        reader = getattr(self.infrastructure, "last_run_event_seq", None)
        if not callable(reader):
            return 0
        return max(0, int(reader(run_id, owner_id or "default_user") or 0))

    def finalize_recovery(
        self,
        run_id: str,
        owner_id: str,
        snapshot: Dict[str, Any],
        checkpoint: Dict[str, Any],
        terminal_seq: int,
        terminal_event: Dict[str, Any],
    ) -> bool:
        if not self.enabled:
            return False
        writer = getattr(self.infrastructure, "finalize_run_recovery", None)
        if not callable(writer):
            return False
        finalized = bool(writer(
            run_id,
            owner_id or "default_user",
            sanitize_persisted_value(snapshot),
            sanitize_persisted_value(checkpoint),
            self.worker_id,
            int(terminal_seq),
            sanitize_persisted_value(terminal_event),
        ))
        if finalized:
            self.stop_heartbeat(run_id)
        return finalized

    def claim_recovery(
        self,
        run_id: str,
        owner_id: str,
        on_lease_lost: Optional[Callable[[], None]] = None,
    ) -> bool:
        if not self.enabled:
            return False
        claimer = getattr(self.infrastructure, "claim_agent_run_recovery", None)
        if not callable(claimer):
            return False
        claimed = bool(claimer(
            run_id,
            owner_id or "default_user",
            self.worker_id,
            self.lease_seconds,
        ))
        if claimed:
            self._start_heartbeat(run_id, owner_id or "default_user", on_lease_lost)
        return claimed

    def release_recovery(self, run_id: str, owner_id: str) -> None:
        self.stop_heartbeat(run_id)
        releaser = getattr(self.infrastructure, "release_agent_run_lease", None)
        if callable(releaser):
            releaser(run_id, owner_id or "default_user", self.worker_id)

    def stop_heartbeat(self, run_id: str) -> None:
        if not run_id:
            return
        with self._heartbeat_lock:
            heartbeat = self._heartbeats.pop(run_id, None)
        if not heartbeat:
            return
        stop, thread = heartbeat
        stop.set()
        if thread is not threading.current_thread():
            thread.join(timeout=max(0.2, self.heartbeat_interval_seconds * 2))

    def _start_heartbeat(
        self,
        run_id: str,
        owner_id: str,
        on_lease_lost: Optional[Callable[[], None]],
    ) -> None:
        if not run_id:
            return
        self.stop_heartbeat(run_id)
        stop = threading.Event()
        thread = threading.Thread(
            target=self._heartbeat_loop,
            args=(run_id, owner_id, stop, on_lease_lost),
            name=f"agent-run-heartbeat-{run_id[-8:]}",
            daemon=True,
        )
        with self._heartbeat_lock:
            self._heartbeats[run_id] = (stop, thread)
        thread.start()

    def _heartbeat_loop(
        self,
        run_id: str,
        owner_id: str,
        stop: threading.Event,
        on_lease_lost: Optional[Callable[[], None]],
    ) -> None:
        heartbeat = getattr(self.infrastructure, "heartbeat_agent_run", None)
        if not callable(heartbeat):
            return
        while not stop.wait(self.heartbeat_interval_seconds):
            try:
                renewed = bool(heartbeat(
                    run_id,
                    owner_id,
                    self.worker_id,
                    self.lease_seconds,
                ))
            except Exception:
                renewed = False
            if renewed:
                continue
            if callable(on_lease_lost):
                on_lease_lost()
            return

    def list_events(self, run_id: str, owner_id: str, after_seq: int = 0, limit: int = 200):
        reader = getattr(self.infrastructure, "list_run_events", None)
        if not callable(reader):
            return []
        return reader(run_id, owner_id, after_seq=after_seq, limit=limit)

    def get_result(self, run_id: str, owner_id: str):
        reader = getattr(self.infrastructure, "get_run_result", None)
        return reader(run_id, owner_id) if callable(reader) else None


def run_snapshot_payload(snapshot: Dict[str, Any]) -> str:
    return json.dumps(snapshot, ensure_ascii=False)
