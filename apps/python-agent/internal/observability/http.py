"""Request correlation and bounded access telemetry."""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextvars import ContextVar
from typing import Any, Awaitable, Callable


_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,63}$")
_request_id_context: ContextVar[str] = ContextVar("request_id", default="")


def normalize_request_id(value: str) -> str:
    candidate = str(value or "").strip()
    return candidate if _REQUEST_ID_RE.fullmatch(candidate) else ""


def current_request_id() -> str:
    return _request_id_context.get()


async def observe_http_request(
    request: Any,
    call_next: Callable[[Any], Awaitable[Any]],
    logger: logging.Logger,
) -> Any:
    request_id = normalize_request_id(request.headers.get("x-request-id")) or uuid.uuid4().hex
    request.state.request_id = request_id
    token = _request_id_context.set(request_id)
    started = time.monotonic()
    status_code = 500
    exception_logged = False
    try:
        response = await call_next(request)
        status_code = int(getattr(response, "status_code", 500) or 500)
        duration_ms = (time.monotonic() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["Server-Timing"] = f"app;dur={duration_ms:.2f}"
        return response
    except Exception:
        exception_logged = True
        logger.exception(
            "http_request request_id=%s method=%s path=%s status=%d duration_ms=%.2f",
            request_id,
            str(getattr(request, "method", "") or ""),
            str(getattr(getattr(request, "url", None), "path", "") or ""),
            status_code,
            (time.monotonic() - started) * 1000,
        )
        raise
    finally:
        if not exception_logged:
            logger.info(
                "http_request request_id=%s method=%s path=%s status=%d duration_ms=%.2f",
                request_id,
                str(getattr(request, "method", "") or ""),
                str(getattr(getattr(request, "url", None), "path", "") or ""),
                status_code,
                (time.monotonic() - started) * 1000,
            )
        _request_id_context.reset(token)
