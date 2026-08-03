"""Thread-safe in-memory fallback for coordination ports."""

from __future__ import annotations

import copy
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from .ports import EventRecord


class InMemoryCoordination:
    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_events_per_stream: int = 1000,
    ) -> None:
        self._clock = clock
        self._max_events_per_stream = max(1, int(max_events_per_stream))
        self._lock = threading.RLock()
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._events: Dict[str, Tuple[float, List[EventRecord]]] = {}
        self._leases: Dict[str, Tuple[float, str]] = {}

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            row = self._cache.get(key)
            if row is None:
                return None
            expires_at, value = row
            if expires_at <= self._clock():
                self._cache.pop(key, None)
                return None
            return copy.deepcopy(value)

    def set(self, key: str, value: Any, *, ttl_s: float) -> None:
        ttl = self._positive_ttl(ttl_s)
        with self._lock:
            self._cache[key] = (self._clock() + ttl, copy.deepcopy(value))

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._cache.pop(key, None) is not None

    def append_event(self, stream: str, payload: Any, *, ttl_s: float) -> EventRecord:
        ttl = self._positive_ttl(ttl_s)
        with self._lock:
            now = self._clock()
            expires_at, records = self._events.get(stream, (0.0, []))
            if expires_at <= now:
                records = []
            sequence = records[-1].sequence + 1 if records else 1
            record = EventRecord(sequence, copy.deepcopy(payload), now)
            records = [*records, record][-self._max_events_per_stream:]
            self._events[stream] = (now + ttl, records)
            return record

    def read_events(
        self,
        stream: str,
        *,
        after_sequence: int = 0,
        limit: int = 200,
    ) -> List[EventRecord]:
        with self._lock:
            row = self._events.get(stream)
            if row is None:
                return []
            expires_at, records = row
            if expires_at <= self._clock():
                self._events.pop(stream, None)
                return []
            bounded_limit = max(1, min(int(limit), self._max_events_per_stream))
            return [
                EventRecord(item.sequence, copy.deepcopy(item.payload), item.created_at)
                for item in records
                if item.sequence > int(after_sequence)
            ][:bounded_limit]

    def acquire_lease(self, key: str, *, ttl_s: float) -> Optional[str]:
        ttl = self._positive_ttl(ttl_s)
        with self._lock:
            now = self._clock()
            current = self._leases.get(key)
            if current is not None and current[0] > now:
                return None
            token = uuid.uuid4().hex
            self._leases[key] = (now + ttl, token)
            return token

    def release_lease(self, key: str, token: str) -> bool:
        with self._lock:
            current = self._leases.get(key)
            if current is None or current[0] <= self._clock():
                self._leases.pop(key, None)
                return False
            if not token or current[1] != token:
                return False
            self._leases.pop(key, None)
            return True

    @staticmethod
    def _positive_ttl(ttl_s: float) -> float:
        ttl = float(ttl_s)
        if ttl <= 0:
            raise ValueError("ttl_s must be positive")
        return ttl
