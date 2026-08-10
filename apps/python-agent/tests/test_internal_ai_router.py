import asyncio
from types import SimpleNamespace

import requests
from fastapi import HTTPException

from internal.handler.internal_ai_router import (
    InternalSimpleAnalysisRequest,
    authorize_internal_request,
    create_internal_ai_router,
    execute_simple_analysis,
)


class FakeLlm:
    def __init__(self, outcome="answer"):
        self.outcome = outcome
        self.calls = 0

    def chat_strict(self, messages, system_prompt=""):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def request_payload():
    return InternalSimpleAnalysisRequest(
        execution_id="exec-1", input="Analyze Agent Runtime", attempt=1,
    )


def test_internal_ai_route_requires_service_credential_and_can_be_disabled():
    for configured, supplied, status_code in (
        ("internal-secret", "", 401),
        ("", "internal-secret", 503),
    ):
        try:
            authorize_internal_request(configured, supplied)
        except HTTPException as exc:
            assert exc.status_code == status_code
        else:
            raise AssertionError("internal request should have been rejected")


def test_internal_ai_route_returns_completed_contract_without_runtime_writes():
    response = asyncio.run(execute_simple_analysis(FakeLlm(), request_payload()))

    assert response == {
        "success": True,
        "data": "answer",
        "error_code": "",
        "execution_outcome": "COMPLETED",
        "retry_disposition": "DO_NOT_RETRY",
        "provider_request_id": "exec-1",
    }


def test_internal_ai_route_distinguishes_safe_retry_and_unknown_outcome():
    safe = asyncio.run(execute_simple_analysis(
        FakeLlm(requests.ConnectTimeout()), request_payload(),
    ))
    unknown = asyncio.run(execute_simple_analysis(
        FakeLlm(requests.ReadTimeout()), request_payload(),
    ))

    assert (safe["execution_outcome"], safe["retry_disposition"]) == (
        "NOT_STARTED", "SAFE_TO_RETRY",
    )
    assert (unknown["execution_outcome"], unknown["retry_disposition"]) == (
        "UNKNOWN", "RECONCILE_REQUIRED",
    )


def test_internal_route_is_hidden_from_public_openapi():
    router = create_internal_ai_router(
        FakeLlm(), SimpleNamespace(internal_api_secret="internal-secret"),
    )
    route = next(item for item in router.routes if item.path.endswith("simple-analysis"))
    assert route.include_in_schema is False
