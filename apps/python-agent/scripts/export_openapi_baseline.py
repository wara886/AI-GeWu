#!/usr/bin/env python3
"""Export the frozen Python API contract without starting external services."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping
from unittest.mock import MagicMock


APP_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = APP_ROOT.parents[1]
DEFAULT_OPENAPI_PATH = REPOSITORY_ROOT / "contracts" / "openapi" / "python-baseline.json"
DEFAULT_INVENTORY_PATH = REPOSITORY_ROOT / "contracts" / "openapi" / "api-inventory.csv"

HTTP_METHODS = ("get", "post", "put", "patch", "delete", "options", "head")
INVENTORY_FIELDS = (
    "method",
    "path",
    "operation_id",
    "auth_required",
    "streaming",
    "request_schema",
    "response_schema",
    "current_runtime_owner",
    "migration_strategy",
    "target_owner",
    "cutover_phase",
    "forward_identity_headers",
    "frontend_consumer",
    "notes",
)
MIGRATION_STRATEGIES = {
    "JAVA_NATIVE",
    "JAVA_PROXY_PYTHON",
    "PYTHON_DIRECT_TEMPORARY",
    "DEPRECATED",
}

PUBLIC_PATHS = {
    "/health",
    "/healthz",
    "/readyz",
    "/api/auth/login",
    "/api/auth/register",
}
REQUIRED_AUTH_PATHS = {
    "/api/auth/me",
    "/api/tools/mcp",
    "/api/tools/mcp/test",
}
JAVA_NATIVE_PREFIXES = (
    "/health",
    "/readyz",
)


def _schema_name(value: Any) -> str:
    if not isinstance(value, Mapping):
        return ""
    ref = str(value.get("$ref") or "")
    if ref:
        return ref.rsplit("/", 1)[-1]
    if value.get("type"):
        return str(value["type"])
    for branch in ("oneOf", "anyOf", "allOf"):
        if isinstance(value.get(branch), list):
            return branch
    return "inline" if value else ""


def _request_schema(operation: Mapping[str, Any]) -> str:
    content = (operation.get("requestBody") or {}).get("content") or {}
    media = content.get("application/json") or content.get("multipart/form-data") or {}
    return _schema_name(media.get("schema") or {})


def _response_schema(operation: Mapping[str, Any]) -> str:
    responses = operation.get("responses") or {}
    for status in ("200", "201", "202", "default"):
        content = (responses.get(status) or {}).get("content") or {}
        if not content:
            continue
        media = content.get("application/json") or content.get("text/event-stream") or next(
            iter(content.values()), {}
        )
        return _schema_name(media.get("schema") or {})
    return ""


def _auth_requirement(path: str) -> str:
    if path in PUBLIC_PATHS:
        return "false"
    if path in REQUIRED_AUTH_PATHS:
        return "true"
    return "conditional"


def _migration(path: str) -> tuple[str, str, str]:
    if path.startswith(JAVA_NATIVE_PREFIXES):
        return "JAVA_NATIVE", "java-control-plane", "M1"
    if path.startswith("/api/"):
        return "JAVA_PROXY_PYTHON", "python-runtime", "M1"
    raise ValueError(f"unclassified API path: {path}")


def _frontend_sources() -> str:
    candidates: list[Path] = []
    for root in (APP_ROOT / "frontend", APP_ROOT / "frontend" / "vue-tools" / "src"):
        if not root.exists():
            continue
        candidates.extend(
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".js", ".ts", ".vue", ".html"}
        )
    return "\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in sorted(set(candidates)))


def _frontend_consumer(path: str, sources: str) -> str:
    literal_prefix = path.split("{", 1)[0].rstrip("/")
    return "true" if literal_prefix and literal_prefix in sources else "false"


def _forward_identity_headers(path: str) -> str:
    if not path.startswith("/api/"):
        return ""
    return "Authorization|X-Anonymous-Session|Cookie"


def build_inventory(openapi: Mapping[str, Any], frontend_sources: str = "") -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path, path_item in sorted((openapi.get("paths") or {}).items()):
        if not isinstance(path_item, Mapping):
            continue
        strategy, target_owner, cutover_phase = _migration(path)
        for method in HTTP_METHODS:
            operation = path_item.get(method)
            if not isinstance(operation, Mapping):
                continue
            rows.append(
                {
                    "method": method.upper(),
                    "path": path,
                    "operation_id": str(operation.get("operationId") or ""),
                    "auth_required": _auth_requirement(path),
                    "streaming": "true" if path == "/api/chat/stream" else "false",
                    "request_schema": _request_schema(operation),
                    "response_schema": _response_schema(operation),
                    "current_runtime_owner": "python",
                    "migration_strategy": strategy,
                    "target_owner": target_owner,
                    "cutover_phase": cutover_phase,
                    "forward_identity_headers": _forward_identity_headers(path),
                    "frontend_consumer": _frontend_consumer(path, frontend_sources),
                    "notes": "SSE v1 compatibility required" if path == "/api/chat/stream" else "",
                }
            )
    invalid = sorted({row["migration_strategy"] for row in rows} - MIGRATION_STRATEGIES)
    if invalid:
        raise ValueError(f"invalid migration strategies: {invalid}")
    return rows


def _build_application():
    os.environ.setdefault("AGI_DEPLOYMENT_ENV", "development")
    os.environ.setdefault("AGI_DOCUMENT_INGEST_WORKER_ENABLED", "false")
    os.environ.setdefault("AGI_RESEARCH_WORKER_ENABLED", "false")
    os.environ.setdefault("AGI_REPRODUCTION_WORKER_ENABLED", "false")
    os.environ.setdefault("AGI_SANDBOX_WORKER_ENABLED", "false")
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))

    from config.config import default_config
    from internal.handler.handler import setup_routes

    cfg = default_config()
    inf = MagicMock(name="openapi_infrastructure")
    inf._pg = None
    inf.ready = SimpleNamespace(
        postgresql="disconnected",
        milvus="disconnected",
        elasticsearch="disconnected",
        kafka="disconnected",
        neo4j="disconnected",
    )
    inf.load_user_skills.return_value = []
    agent = MagicMock(name="openapi_agent")
    agent.paper_daily_runner = None
    agent.rag.loaded = False
    return setup_routes(agent, inf, cfg)


def export_contract(
    openapi_path: Path = DEFAULT_OPENAPI_PATH,
    inventory_path: Path = DEFAULT_INVENTORY_PATH,
) -> tuple[int, int]:
    schema = _build_application().openapi()
    rows = build_inventory(schema, _frontend_sources())
    openapi_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    openapi_path.write_text(
        json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with inventory_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INVENTORY_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(schema.get("paths") or {}), len(rows)


def main(_argv: Iterable[str] | None = None) -> int:
    path_count, operation_count = export_contract()
    print(f"OPENAPI_BASELINE_OK paths={path_count} operations={operation_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
