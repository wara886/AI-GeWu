"""File-backed snapshots for repeatable Web source acquisition.

The cache stores only inspectable provider candidates. It never receives API
keys and it does not cache generated answers or product policy scores.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse, urlunparse


_SNAPSHOT_SCHEMA_VERSION = 2
_MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024
_SNAPSHOT_LOCK = threading.RLock()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _iso_utc(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def _public_endpoint(value: str) -> str:
    parsed = urlparse(str(value or ""))
    host = (parsed.hostname or "").lower()
    port = f":{parsed.port}" if parsed.port else ""
    return urlunparse((parsed.scheme.lower(), f"{host}{port}", parsed.path or "/", "", "", ""))


def _provider_candidates(response: Dict[str, Any]) -> Dict[str, Any]:
    rows = response.get("results") if isinstance(response, dict) else []
    return {
        "results": [dict(row) for row in (rows or []) if isinstance(row, dict)],
    }


@dataclass(frozen=True)
class SnapshotLookup:
    response: Optional[Dict[str, Any]]
    provenance: Dict[str, Any]


class WebSourceSnapshotCache:
    """Persist raw provider candidates with a bounded TTL and integrity hash."""

    def __init__(
        self,
        root: str,
        *,
        dynamic_ttl_s: int,
        static_ttl_s: int,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.dynamic_ttl_s = max(1, int(dynamic_ttl_s))
        self.static_ttl_s = max(1, int(static_ttl_s))

    @staticmethod
    def _request_descriptor(
        provider: str,
        endpoint: str,
        payload: Dict[str, Any],
        request_identity: str = "",
    ) -> Dict[str, Any]:
        descriptor = {
            "provider": str(provider or "").strip().lower(),
            "endpoint": _public_endpoint(endpoint),
        }
        identity = str(request_identity or "").strip()
        if identity:
            descriptor["request_identity"] = identity
            descriptor["request_shape"] = {
                key: value for key, value in dict(payload).items() if key != "query"
            }
        else:
            descriptor["payload"] = dict(payload)
        return descriptor

    def request_fingerprint(
        self,
        provider: str,
        endpoint: str,
        payload: Dict[str, Any],
        *,
        request_identity: str = "",
    ) -> str:
        return _sha256(self._request_descriptor(provider, endpoint, payload, request_identity))

    def _path(self, cache_key: str) -> Path:
        return self.root / cache_key[:2] / f"{cache_key}.json"

    @staticmethod
    def _provenance(
        *,
        cache_key: str,
        source: str,
        cache_hit: bool,
        snapshot: Optional[Dict[str, Any]] = None,
        reason: str = "",
        now: float,
        current_request_sha256: str = "",
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "source_acquisition": source,
            "source_cache_enabled": True,
            "source_cache_hit": cache_hit,
            "source_cache_key": cache_key,
            "http_request_count": 0 if cache_hit else 1,
        }
        if reason:
            result["source_cache_reason"] = reason
        if snapshot:
            result.update({
                "source_snapshot_sha256": str(snapshot.get("snapshot_sha256") or ""),
                "source_snapshot_fetched_at": str(snapshot.get("fetched_at") or ""),
                "source_snapshot_expires_at": str(snapshot.get("expires_at") or ""),
                "source_snapshot_dynamic": bool(snapshot.get("dynamic")),
                "source_snapshot_age_ms": max(
                    0,
                    int((now - float(snapshot.get("fetched_at_epoch") or now)) * 1000),
                ),
            })
            acquired_sha256 = str(snapshot.get("acquired_request_sha256") or "")
            if current_request_sha256 and acquired_sha256:
                result["source_replay_request_changed"] = current_request_sha256 != acquired_sha256
        return result

    def lookup(
        self,
        provider: str,
        endpoint: str,
        payload: Dict[str, Any],
        *,
        request_identity: str = "",
        now: Optional[float] = None,
    ) -> SnapshotLookup:
        current = float(time.time() if now is None else now)
        descriptor = self._request_descriptor(provider, endpoint, payload, request_identity)
        cache_key = _sha256(descriptor)
        current_request_sha256 = _sha256(dict(payload))
        path = self._path(cache_key)
        if not path.is_file():
            return SnapshotLookup(None, self._provenance(
                cache_key=cache_key,
                source="cache_miss",
                cache_hit=False,
                reason="not_found",
                now=current,
            ))

        with _SNAPSHOT_LOCK:
            try:
                raw = path.read_bytes()
                if len(raw) > _MAX_SNAPSHOT_BYTES:
                    raise ValueError("snapshot_too_large")
                snapshot = json.loads(raw)
                if not isinstance(snapshot, dict):
                    raise ValueError("snapshot_not_object")
                claimed_digest = str(snapshot.get("snapshot_sha256") or "")
                core = dict(snapshot)
                core.pop("snapshot_sha256", None)
                if int(core.get("schema_version") or 0) != _SNAPSHOT_SCHEMA_VERSION:
                    raise ValueError("schema_mismatch")
                if str(core.get("cache_key") or "") != cache_key:
                    raise ValueError("cache_key_mismatch")
                if dict(core.get("request") or {}) != descriptor:
                    raise ValueError("request_mismatch")
                if claimed_digest != _sha256(core):
                    raise ValueError("snapshot_hash_mismatch")
                response = dict(core.get("response") or {})
                if str(core.get("response_sha256") or "") != _sha256(response):
                    raise ValueError("response_hash_mismatch")
                acquired_request = dict(core.get("acquired_request") or {})
                if str(core.get("acquired_request_sha256") or "") != _sha256(acquired_request):
                    raise ValueError("acquired_request_hash_mismatch")
                if current >= float(core.get("expires_at_epoch") or 0):
                    path.unlink(missing_ok=True)
                    return SnapshotLookup(None, self._provenance(
                        cache_key=cache_key,
                        source="cache_miss",
                        cache_hit=False,
                        snapshot=snapshot,
                        reason="expired",
                        now=current,
                        current_request_sha256=current_request_sha256,
                    ))
                return SnapshotLookup(response, self._provenance(
                    cache_key=cache_key,
                    source="cache_snapshot",
                    cache_hit=True,
                    snapshot=snapshot,
                    now=current,
                    current_request_sha256=current_request_sha256,
                ))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                return SnapshotLookup(None, self._provenance(
                    cache_key=cache_key,
                    source="cache_miss",
                    cache_hit=False,
                    reason="invalid_snapshot",
                    now=current,
                ))

    def store(
        self,
        provider: str,
        endpoint: str,
        payload: Dict[str, Any],
        response: Dict[str, Any],
        *,
        dynamic: bool,
        request_identity: str = "",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        current = float(time.time() if now is None else now)
        descriptor = self._request_descriptor(provider, endpoint, payload, request_identity)
        cache_key = _sha256(descriptor)
        ttl_s = self.dynamic_ttl_s if dynamic else self.static_ttl_s
        expires = current + ttl_s
        candidates = _provider_candidates(response)
        core: Dict[str, Any] = {
            "schema_version": _SNAPSHOT_SCHEMA_VERSION,
            "cache_key": cache_key,
            "request": descriptor,
            "acquired_request": dict(payload),
            "acquired_request_sha256": _sha256(dict(payload)),
            "response": candidates,
            "response_sha256": _sha256(candidates),
            "dynamic": bool(dynamic),
            "fetched_at_epoch": current,
            "fetched_at": _iso_utc(current),
            "expires_at_epoch": expires,
            "expires_at": _iso_utc(expires),
        }
        snapshot = {**core, "snapshot_sha256": _sha256(core)}
        encoded = json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        if len(encoded) > _MAX_SNAPSHOT_BYTES:
            return self._provenance(
                cache_key=cache_key,
                source="live_uncached",
                cache_hit=False,
                reason="snapshot_too_large",
                now=current,
            )

        path = self._path(cache_key)
        with _SNAPSHOT_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".web-source-", suffix=".tmp", dir=path.parent)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb") as handle:
                    handle.write(encoded)
                    handle.flush()
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return self._provenance(
            cache_key=cache_key,
            source="live_snapshot",
            cache_hit=False,
            snapshot=snapshot,
            now=current,
            current_request_sha256=_sha256(dict(payload)),
        )
