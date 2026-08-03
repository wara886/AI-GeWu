"""Storage-agnostic coordination contracts for optional Redis adapters."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol


_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")


def scoped_key(
    namespace: str,
    item_key: str,
    *,
    owner_id: str,
    environment: str,
    schema_version: int = 1,
) -> str:
    normalized_namespace = str(namespace or "").strip().lower()
    normalized_environment = str(environment or "").strip().lower()
    owner = str(owner_id or "").strip()
    item = str(item_key or "").strip()
    if not _NAMESPACE_RE.fullmatch(normalized_namespace):
        raise ValueError("invalid coordination namespace")
    if not _NAMESPACE_RE.fullmatch(normalized_environment):
        raise ValueError("invalid coordination environment")
    if not owner:
        raise ValueError("owner_id is required")
    if not item:
        raise ValueError("item_key is required")
    version = int(schema_version)
    if version <= 0:
        raise ValueError("schema_version must be positive")
    owner_hash = hashlib.sha256(owner.encode("utf-8")).hexdigest()[:20]
    item_hash = hashlib.sha256(item.encode("utf-8")).hexdigest()
    return f"gewu:{normalized_environment}:v{version}:{normalized_namespace}:owner:{owner_hash}:{item_hash}"


@dataclass(frozen=True)
class EventRecord:
    sequence: int
    payload: Any
    created_at: float


class CachePort(Protocol):
    def get(self, key: str) -> Optional[Any]: ...

    def set(self, key: str, value: Any, *, ttl_s: float) -> None: ...

    def delete(self, key: str) -> bool: ...


class EventPort(Protocol):
    def append_event(self, stream: str, payload: Any, *, ttl_s: float) -> EventRecord: ...

    def read_events(self, stream: str, *, after_sequence: int = 0, limit: int = 200) -> List[EventRecord]: ...


class LeasePort(Protocol):
    def acquire_lease(self, key: str, *, ttl_s: float) -> Optional[str]: ...

    def release_lease(self, key: str, token: str) -> bool: ...
