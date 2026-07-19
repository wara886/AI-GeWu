"""Shadow persistence boundary for durable Agent runs."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Protocol


class RunRepository(Protocol):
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


def run_snapshot_payload(snapshot: Dict[str, Any]) -> str:
    return json.dumps(snapshot, ensure_ascii=False)
