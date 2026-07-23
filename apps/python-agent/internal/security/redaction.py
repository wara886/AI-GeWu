"""Last-line log redaction for credentials accidentally included in messages."""

import logging
import re
from typing import Any


_PATTERNS = (
    (re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^:/\s]+:)([^@/\s]+)(@)"), r"\1***\3"),
    (re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/-]{12,}={0,2}"), r"\1 ***"),
    (re.compile(r"\btvly-[A-Za-z0-9_-]{12,}\b"), "tvly-***"),
    (re.compile(r"\b(?:sk|pk)-[A-Za-z0-9_-]{16,}\b"), "key-***"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|secret)"
            r"(\s*[:=]\s*)(['\"]?)[^'\"\s,;]+\3"
        ),
        r"\1\2***",
    ),
)


def redact_sensitive_text(value: Any) -> str:
    text = str(value)
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class SensitiveDataFilter(logging.Filter):
    """Render a record once, redact it, and prevent args from restoring secrets."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_sensitive_text(record.getMessage())
        record.args = ()
        return True
