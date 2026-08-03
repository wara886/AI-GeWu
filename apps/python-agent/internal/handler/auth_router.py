"""Authentication and account lifecycle HTTP routes."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from internal.auth import AuthService, TokenError
from internal.services.account_lifecycle_service import (
    AccountDeletionError,
    AccountLifecycleService,
    ActiveAccountRunsError,
)


logger = logging.getLogger(__name__)


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=64)


def authorization_payload(auth: AuthService, authorization: Optional[str]) -> Dict[str, Any]:
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail={"code": "missing_token", "error": "缺少 Authorization 头"},
        )
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail={"code": "invalid_token", "error": "无效的 Authorization 头"},
        )
    token = authorization.split(" ", 1)[1].strip()
    try:
        return auth.verify_token(token)
    except TokenError as exc:
        raise HTTPException(
            status_code=401,
            detail={"code": "invalid_token", "error": str(exc)},
        ) from exc


def create_auth_router(
    auth: AuthService,
    account_lifecycle: AccountLifecycleService,
) -> APIRouter:
    router = APIRouter()

    @router.post("/api/auth/register")
    async def auth_register(req: AuthRequest):
        try:
            return auth.register(req.username, req.password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("账号注册失败")
            raise HTTPException(status_code=500, detail="账号注册失败") from exc

    @router.post("/api/auth/login")
    async def auth_login(req: AuthRequest):
        try:
            return auth.login(req.username, req.password)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("账号登录失败")
            raise HTTPException(status_code=500, detail="账号登录失败") from exc

    @router.get("/api/auth/me")
    async def auth_me(authorization: Optional[str] = Header(default=None)):
        payload = authorization_payload(auth, authorization)
        return {
            "user_id": str(payload.get("sub") or ""),
            "username": str(payload.get("username") or ""),
            "expires_at": int(payload.get("exp") or 0),
            "success": True,
        }

    @router.delete("/api/auth/me")
    async def auth_delete_me(authorization: Optional[str] = Header(default=None)):
        payload = authorization_payload(auth, authorization)
        owner = str(payload.get("sub") or "")
        try:
            await asyncio.to_thread(account_lifecycle.delete_account, owner)
        except ActiveAccountRunsError as exc:
            raise HTTPException(
                status_code=409,
                detail="仍有后台任务正在运行，请先取消或等待完成",
            ) from exc
        except AccountDeletionError as exc:
            raise HTTPException(status_code=500, detail="账号删除失败，数据未确认清理完成") from exc
        return {"success": True, "deleted": True}

    return router
