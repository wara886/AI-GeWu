import asyncio
import re
import secrets
from typing import Any, Dict

import requests
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from config.config import APIConfig
from internal.llm.llm import Message


class InternalSimpleAnalysisRequest(BaseModel):
    execution_id: str = Field(..., min_length=1, max_length=128)
    input: str = Field(..., min_length=1, max_length=12000)
    attempt: int = Field(default=1, ge=1, le=3)


def create_internal_ai_router(llm, cfg: APIConfig) -> APIRouter:
    router = APIRouter()

    @router.post("/internal/v1/ai/simple-analysis", include_in_schema=False)
    async def simple_analysis(
        request: InternalSimpleAnalysisRequest,
        internal_token: str = Header(default="", alias="X-GeWu-Internal-Token"),
    ):
        configured_secret = str(getattr(cfg, "internal_api_secret", "") or "")
        authorize_internal_request(configured_secret, internal_token)
        return await execute_simple_analysis(llm, request)

    return router


def authorize_internal_request(configured_secret: str, supplied_token: str) -> None:
    if not configured_secret:
        raise HTTPException(status_code=503, detail="internal AI API is disabled")
    if not supplied_token or not secrets.compare_digest(supplied_token, configured_secret):
        raise HTTPException(status_code=401, detail="invalid internal credential")


async def execute_simple_analysis(
    llm, request: InternalSimpleAnalysisRequest,
) -> Dict[str, Any]:
    try:
        output = await asyncio.to_thread(
            llm.chat_strict,
            [Message(role="user", content=request.input)],
            "分析用户输入并给出直接、准确、结构清晰的回答。",
        )
        return _result(
            success=True,
            data=output,
            execution_outcome="COMPLETED",
            retry_disposition="DO_NOT_RETRY",
            provider_request_id=request.execution_id,
        )
    except requests.ConnectTimeout:
        return _result(
            error_code="connect_timeout",
            execution_outcome="NOT_STARTED",
            retry_disposition="SAFE_TO_RETRY",
        )
    except requests.ReadTimeout:
        return _unknown("read_timeout", request.execution_id)
    except requests.ConnectionError:
        return _unknown("connection_lost", request.execution_id)
    except Exception as exc:
        return _classify_provider_error(exc, request.execution_id)


def _classify_provider_error(exc: Exception, execution_id: str) -> Dict[str, Any]:
    message = str(exc)
    matched = re.search(r"(?:状态|status)\s+(\d{3})", message, re.IGNORECASE)
    status_code = int(matched.group(1)) if matched else 0
    if status_code in {408, 429}:
        return _result(
            error_code=f"provider_http_{status_code}",
            execution_outcome="NOT_STARTED",
            retry_disposition="SAFE_TO_RETRY",
        )
    if 400 <= status_code < 500:
        return _result(
            error_code=f"provider_http_{status_code}",
            execution_outcome="NOT_STARTED",
            retry_disposition="DO_NOT_RETRY",
        )
    if status_code >= 500:
        return _unknown(f"provider_http_{status_code}", execution_id)
    return _result(
        error_code="provider_rejected",
        execution_outcome="NOT_STARTED",
        retry_disposition="DO_NOT_RETRY",
    )


def _unknown(error_code: str, execution_id: str) -> Dict[str, Any]:
    return _result(
        error_code=error_code,
        execution_outcome="UNKNOWN",
        retry_disposition="RECONCILE_REQUIRED",
        provider_request_id=execution_id,
    )


def _result(
    *,
    success: bool = False,
    data: str = "",
    error_code: str = "",
    execution_outcome: str,
    retry_disposition: str,
    provider_request_id: str = "",
) -> Dict[str, Any]:
    return {
        "success": success,
        "data": data,
        "error_code": error_code,
        "execution_outcome": execution_outcome,
        "retry_disposition": retry_disposition,
        "provider_request_id": provider_request_id,
    }
