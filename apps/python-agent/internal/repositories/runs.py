"""Shadow persistence boundary for durable Agent runs."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Protocol


class RunRepository(Protocol):
    def begin(self, snapshot: Dict[str, Any], owner_id: str) -> None:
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
    ) -> bool:
        ...

    def shadow_write(self, snapshot: Dict[str, Any], owner_id: str) -> None:
        ...


class InfrastructureRunRepository:
    """Adapter that writes a terminal runtime snapshot to additive tables."""

    def __init__(self, infrastructure: Any, enabled: bool = False):
        self.infrastructure = infrastructure
        self.enabled = bool(enabled)

    def shadow_write(self, snapshot: Dict[str, Any], owner_id: str) -> None:
        if not self.enabled:
            return
        writer = getattr(self.infrastructure, "shadow_write_run", None)
        if not callable(writer):
            return
        writer(snapshot, owner_id or "default_user")

    def begin(self, snapshot: Dict[str, Any], owner_id: str) -> None:
        if not self.enabled:
            return
        writer = getattr(self.infrastructure, "begin_shadow_run", None)
        if callable(writer):
            writer(snapshot, owner_id or "default_user")

    def append_event(self, run_id: str, seq: int, event: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        writer = getattr(self.infrastructure, "append_run_event", None)
        if callable(writer):
            writer(run_id, seq, event)

    def write_checkpoint(self, run_id: str, owner_id: str, checkpoint: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        writer = getattr(self.infrastructure, "write_run_checkpoint", None)
        if callable(writer):
            writer(run_id, owner_id or "default_user", checkpoint)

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
    ) -> bool:
        if not self.enabled:
            return False
        writer = getattr(self.infrastructure, "finalize_run_recovery", None)
        if not callable(writer):
            return False
        return bool(writer(run_id, owner_id or "default_user", snapshot, checkpoint))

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
