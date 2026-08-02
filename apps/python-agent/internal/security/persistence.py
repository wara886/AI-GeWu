"""Sanitize content at durable persistence boundaries."""

from __future__ import annotations

import json
import re
from typing import Any

from .redaction import redact_sensitive_text


_UNSAFE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_persisted_text(value: Any) -> str:
    """Redact credentials and remove controls rejected by PostgreSQL text/jsonb."""

    cleaned = str(value or "")
    cleaned = re.sub(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
        "[已隐藏私钥]",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
        "[已隐藏JWT]",
        cleaned,
    )
    cleaned = re.sub(r"\bAKIA[0-9A-Z]{16}\b", "AKIA[已隐藏]", cleaned)
    cleaned = re.sub(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b",
        "[已隐藏GitHub令牌]",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(
        r"(?i)(api[_-]?key|token|secret|password|passwd|密码)\s*[:=]\s*['\"]?[^'\"\s,;]+",
        lambda match: f"{match.group(1)}=[已隐藏]",
        cleaned,
    )
    cleaned = re.sub(r"(?i)bearer\s+[a-z0-9._\-]+", "bearer [已隐藏]", cleaned)
    cleaned = redact_sensitive_text(cleaned)
    cleaned = re.sub(r"sk-[A-Za-z0-9_\-]{12,}", "sk-[已隐藏]", cleaned)
    cleaned = re.sub(
        r"(?i)\b(https?://)([^/\s:@]+):([^/\s@]+)@",
        r"\1[已隐藏凭据]@",
        cleaned,
    )
    return _UNSAFE_CONTROL_CHARS.sub("", cleaned)


def sanitize_persisted_value(value: Any) -> Any:
    """Recursively sanitize JSON-compatible durable payloads."""

    if isinstance(value, str):
        return sanitize_persisted_text(value)
    if isinstance(value, dict):
        return {
            sanitize_persisted_text(key) if isinstance(key, str) else key: sanitize_persisted_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize_persisted_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_persisted_value(item) for item in value)
    return value


def sanitize_persisted_json(value: str) -> str:
    """Sanitize a serialized JSON payload while preserving valid JSON shape."""

    try:
        decoded = json.loads(str(value or "{}"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return sanitize_persisted_text(value)
    return json.dumps(sanitize_persisted_value(decoded), ensure_ascii=False)
