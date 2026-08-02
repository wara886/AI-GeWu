"""Task snapshot persistence boundary.

The adapter deliberately delegates storage to the existing Infrastructure
methods. This establishes ownership and filtering at the boundary without
changing the current PostgreSQL schema or snapshot wire format.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Protocol

from internal.security.persistence import sanitize_persisted_json


class SnapshotRepository(Protocol):
    def save(self, task_id: str, state_json: str) -> Optional[bool]:
        ...

    def list(self, limit: int = 50, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
        ...

    def get(self, task_id: str, owner_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        ...

    def update_intent_shadow(
        self,
        task_id: str,
        owner_id: str,
        query_sha256: str,
        hybrid_shadow: Dict[str, Any],
    ) -> bool:
        ...

    def mark_interrupted_hybrid_shadows(self) -> int:
        ...


def _snapshot_owner(snapshot: Dict[str, Any]) -> str:
    state = snapshot.get("state") if isinstance(snapshot.get("state"), dict) else {}
    return str(
        state.get("user_id")
        or snapshot.get("user_id")
        or "default_user"
    )


class InfrastructureSnapshotRepository:
    """Compatibility adapter over the existing Infrastructure storage API."""

    def __init__(self, infrastructure: Any):
        self.infrastructure = infrastructure

    def save(self, task_id: str, state_json: str) -> Optional[bool]:
        return self.infrastructure.save_snapshot(task_id, sanitize_persisted_json(state_json))

    def list(self, limit: int = 50, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = list(self.infrastructure.list_snapshots(limit=max(1, int(limit or 50))) or [])
        if not owner_id:
            return rows
        scoped_owner = str(owner_id or "default_user")
        return [row for row in rows if _snapshot_owner(row) == scoped_owner]

    def get(self, task_id: str, owner_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        row = self.infrastructure.get_snapshot(task_id)
        if not row or (owner_id and _snapshot_owner(row) != str(owner_id)):
            return None
        return row

    def update_intent_shadow(
        self,
        task_id: str,
        owner_id: str,
        query_sha256: str,
        hybrid_shadow: Dict[str, Any],
    ) -> bool:
        updater = getattr(self.infrastructure, "update_snapshot_intent_shadow", None)
        if not callable(updater):
            return False
        return bool(updater(task_id, owner_id, query_sha256, hybrid_shadow))

    def mark_interrupted_hybrid_shadows(self) -> int:
        updater = getattr(self.infrastructure, "mark_interrupted_hybrid_shadows", None)
        if not callable(updater):
            return 0
        return max(0, int(updater() or 0))


def snapshot_state_json(state: Dict[str, Any]) -> str:
    """Serialize state consistently for callers that need a repository payload."""

    return json.dumps(state, ensure_ascii=False)
