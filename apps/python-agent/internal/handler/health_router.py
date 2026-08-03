"""Health and readiness HTTP routes."""

from __future__ import annotations

import os
from typing import Any, Dict, List

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from config.config import APIConfig
from internal.infra.infra import Infrastructure
from internal.sandbox import sandbox_status


_DEPENDENCY_NAMES = ("postgresql", "milvus", "elasticsearch", "kafka", "neo4j")


def dependency_health(inf: Infrastructure, cfg: APIConfig) -> Dict[str, Any]:
    states = {
        name: str(getattr(inf.ready, name, "unknown") or "unknown")
        for name in _DEPENDENCY_NAMES
    }
    configured = {
        "postgresql": bool(getattr(cfg, "pg_host", "")),
        "milvus": bool(getattr(cfg, "milvus_host", "")),
        "elasticsearch": bool(getattr(cfg, "es_addresses", [])),
        "kafka": bool(getattr(cfg, "kafka_brokers", [])),
        "neo4j": bool(getattr(cfg, "neo4j_enabled", False)),
    }
    degraded = [
        name
        for name in _DEPENDENCY_NAMES
        if configured[name] and states[name] != "connected"
    ]
    return {"states": states, "configured": configured, "degraded": degraded}


def required_dependencies(cfg: APIConfig) -> List[str]:
    configured = os.environ.get("AGI_READY_REQUIRED")
    if configured is None:
        return ["postgresql"] if getattr(cfg, "pg_host", "") else []
    requested = [item.strip().lower() for item in configured.split(",") if item.strip()]
    return list(dict.fromkeys(item for item in requested if item in _DEPENDENCY_NAMES))


def postgres_is_live(inf: Infrastructure) -> bool:
    if str(getattr(inf.ready, "postgresql", "")) != "connected":
        return False
    connection = getattr(inf, "_pg", None)
    if connection is None:
        return False
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            return cursor.fetchone()[0] == 1
    except Exception:
        return False


def readiness_health(inf: Infrastructure, cfg: APIConfig) -> Dict[str, Any]:
    health = dependency_health(inf, cfg)
    required = required_dependencies(cfg)
    unavailable = []
    for name in required:
        available = (
            postgres_is_live(inf)
            if name == "postgresql"
            else health["states"][name] == "connected"
        )
        if not available:
            unavailable.append(name)
    return {
        **health,
        "required": required,
        "unavailable": unavailable,
        "ready": not unavailable,
    }


def create_health_router(inf: Infrastructure, cfg: APIConfig) -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    async def health():
        report = dependency_health(inf, cfg)
        return {
            "status": "degraded" if report["degraded"] else "ok",
            **report["states"],
            "configured": report["configured"],
            "degraded_dependencies": report["degraded"],
        }

    @router.get("/healthz", response_class=PlainTextResponse)
    async def healthz():
        return "ok"

    @router.get("/readyz", response_class=PlainTextResponse)
    async def readyz():
        readiness = readiness_health(inf, cfg)
        if readiness["ready"]:
            return PlainTextResponse("ready", status_code=200)
        missing = ",".join(readiness["unavailable"])
        return PlainTextResponse(f"not ready: {missing}", status_code=503)

    @router.get("/api/sandbox/status")
    async def api_sandbox_status():
        return {"success": True, "sandbox": sandbox_status(cfg)}

    return router
