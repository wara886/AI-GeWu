import asyncio
import logging
from types import SimpleNamespace

from starlette.responses import PlainTextResponse

from internal.observability import (
    current_request_id,
    normalize_request_id,
    observe_http_request,
)


def _request(request_id: str = ""):
    return SimpleNamespace(
        headers={"x-request-id": request_id},
        state=SimpleNamespace(),
        method="GET",
        url=SimpleNamespace(path="/api/status"),
    )


def test_request_id_validation_rejects_untrusted_values():
    assert normalize_request_id("trace-12345678") == "trace-12345678"
    assert normalize_request_id("short") == ""
    assert normalize_request_id("../sensitive value") == ""
    assert normalize_request_id("x" * 65) == ""


def test_observer_returns_correlation_and_timing_headers(caplog):
    request = _request("trace-12345678")

    async def call_next(_request):
        assert current_request_id() == "trace-12345678"
        return PlainTextResponse("ok", status_code=202)

    with caplog.at_level(logging.INFO):
        response = asyncio.run(
            observe_http_request(request, call_next, logging.getLogger("test.http"))
        )

    assert response.status_code == 202
    assert response.headers["x-request-id"] == "trace-12345678"
    assert response.headers["server-timing"].startswith("app;dur=")
    assert request.state.request_id == "trace-12345678"
    assert current_request_id() == ""
    assert "path=/api/status status=202" in caplog.text


def test_observer_replaces_invalid_request_id():
    request = _request("unsafe request id")

    async def call_next(_request):
        return PlainTextResponse("ok")

    response = asyncio.run(
        observe_http_request(request, call_next, logging.getLogger("test.http"))
    )

    generated = response.headers["x-request-id"]
    assert len(generated) == 32
    assert generated != "unsafe request id"


def test_observer_logs_exception_once_and_restores_context(caplog):
    request = _request("trace-exception-1")

    async def call_next(_request):
        raise RuntimeError("expected failure")

    with caplog.at_level(logging.ERROR):
        try:
            asyncio.run(
                observe_http_request(request, call_next, logging.getLogger("test.http"))
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("observer must preserve downstream exceptions")

    assert caplog.text.count("request_id=trace-exception-1") == 1
    assert "status=500" in caplog.text
    assert current_request_id() == ""
