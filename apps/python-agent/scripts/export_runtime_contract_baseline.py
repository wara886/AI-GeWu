#!/usr/bin/env python3
"""Export deterministic Python runtime contracts for the Java migration."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any


APP_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = APP_ROOT.parents[1]
CHECKPOINT_OUTPUT_ROOT = REPOSITORY_ROOT / "contracts" / "checkpoint" / "v1"
SSE_OUTPUT_ROOT = REPOSITORY_ROOT / "contracts" / "sse" / "v1"
DATABASE_OUTPUT_ROOT = REPOSITORY_ROOT / "contracts" / "database" / "v1"
SHADOW_OUTPUT_ROOT = REPOSITORY_ROOT / "contracts" / "shadow" / "v1"
CHECKPOINT_V2_OUTPUT_ROOT = REPOSITORY_ROOT / "contracts" / "checkpoint" / "v2" / "golden"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from internal.runtime.graph import (  # noqa: E402
    DEFAULT_EXECUTOR_VERSION,
    GraphCallResult,
    GraphNode,
    GraphRuntime,
    GraphRuntimeConfig,
    NodeStatus,
    TaskGraph,
    node_input_hash,
    result_receipt,
)
from internal.handler.handler import _sse_event  # noqa: E402
from internal.infra.infra import CHECKPOINT_DEFAULT_MIGRATION, Infrastructure  # noqa: E402


def _execute_success(node: GraphNode, upstream: dict[str, str], _cancel) -> GraphCallResult:
    prefix = "|".join(upstream.values())
    return GraphCallResult(True, payload=f"{prefix}:{node.id}" if prefix else f"result:{node.id}")


def _simple() -> dict[str, Any]:
    graph = TaskGraph(
        [
            GraphNode("retrieve", "检索", "rag", params={"query": "contract fixture"}),
            GraphNode("answer", "生成", "chat", depends_on=["retrieve"]),
        ]
    )
    runtime = GraphRuntime(graph, _execute_success)
    runtime.execute()
    return runtime.checkpoint()


def _retry() -> dict[str, Any]:
    calls = 0

    def execute(node, upstream, cancel):
        nonlocal calls
        calls += 1
        if calls == 1:
            return GraphCallResult(False, error="temporary fixture failure", retryable=True)
        return _execute_success(node, upstream, cancel)

    graph = TaskGraph([GraphNode("retryable", "可重试工具", "tool")])
    runtime = GraphRuntime(
        graph,
        execute,
        config=GraphRuntimeConfig(max_attempts=2, retry_delay_ms=0),
    )
    runtime.execute()
    return runtime.checkpoint()


def _race() -> dict[str, Any]:
    fast = GraphNode("fast", "快速来源", "source-a", race_group="recall")
    slow = GraphNode("slow", "慢速来源", "source-b", race_group="recall")
    graph = TaskGraph([fast, slow])
    fast.status = NodeStatus.DONE
    fast.result = "winner evidence"
    fast.attempt_count = 1
    fast.input_hash = node_input_hash(fast, {}, DEFAULT_EXECUTOR_VERSION)
    fast.receipt = result_receipt(fast.result)
    slow.status = NodeStatus.SKIPPED
    runtime = GraphRuntime(graph, _execute_success)
    return runtime.checkpoint()


def _replan() -> dict[str, Any]:
    def execute(node, upstream, cancel):
        if node.id == "primary":
            return GraphCallResult(False, error="primary unavailable", retryable=False)
        return _execute_success(node, upstream, cancel)

    def replan(_reason, _graph, _failed):
        return [GraphNode("fallback", "替代来源", "backup", depends_on=["primary"])]

    graph = TaskGraph([GraphNode("primary", "主要来源", "source")])
    runtime = GraphRuntime(
        graph,
        execute,
        config=GraphRuntimeConfig(max_attempts=1, replan_enabled=True, max_replan=1),
        replanner=replan,
    )
    runtime.execute()
    return runtime.checkpoint()


def _side_effect() -> dict[str, Any]:
    graph = TaskGraph(
        [
            GraphNode(
                "publish",
                "发布产物",
                "artifact.publish",
                params={"artifact_id": "fixture-artifact"},
                side_effecting=True,
                idempotency_key="fixture-publish-v1",
            )
        ]
    )

    def execute(_node, _upstream, _cancel):
        return GraphCallResult(
            True,
            payload="published:fixture-artifact",
            receipt={"kind": "external_receipt", "id": "fixture-receipt-1"},
        )

    runtime = GraphRuntime(graph, execute)
    runtime.execute()
    return runtime.checkpoint()


def _assert_json_portable(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, float, str}:
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_json_portable(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} contains a non-string object key: {type(key).__name__}")
            _assert_json_portable(item, f"{path}.{key}")
        return
    raise TypeError(f"{path} contains a non-JSON runtime type: {type(value).__name__}")


def export_checkpoint_fixtures(output_root: Path = CHECKPOINT_OUTPUT_ROOT) -> dict[str, str]:
    fixtures = {
        "simple.json": _simple(),
        "retry.json": _retry(),
        "race.json": _race(),
        "replan.json": _replan(),
        "side-effect.json": _side_effect(),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    versions: dict[str, str] = {}
    for name, value in fixtures.items():
        _assert_json_portable(value)
        output_root.joinpath(name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        versions[name] = str(value["checkpoint_version"])
    output_root.joinpath("type-audit.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "audited_fixture_count": len(fixtures),
                "params_allowed_json_types": ["null", "boolean", "number", "string", "array", "object"],
                "forbidden_python_runtime_types": ["datetime", "Path", "Enum", "Decimal", "tuple", "set", "custom_object"],
                "result": "passed",
                "validator": "recursive exact-type allowlist plus json.dumps(allow_nan=False)",
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return versions


SSE_FIXTURES: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "chat-success.sse": [
        ("start", {"message": "你好", "task_id": "task_fixture_success", "trace_id": "trace_fixture_success"}),
        ("stage", {"stage": "received", "message": "已收到请求"}),
        ("route", {"mode": "chat"}),
        ("token", {"content": "你好"}),
        ("delta", {"text": "你好"}),
        ("stage", {"stage": "answer", "message": "正在输出回答..."}),
        ("final", {"success": True, "mode": "chat", "answer": "你好", "task": {"task_id": "task_fixture_success"}}),
        ("done", {"success": True, "mode": "chat", "answer": "你好", "task": {"task_id": "task_fixture_success"}}),
    ],
    "chat-error.sse": [
        ("start", {"message": "触发错误样本", "task_id": "task_fixture_error", "trace_id": "trace_fixture_error"}),
        ("stage", {"stage": "received", "message": "已收到请求"}),
        ("error", {"message": "fixture error"}),
        ("done", {"success": False}),
    ],
    "chat-cancel.sse": [
        ("start", {"message": "取消样本", "task_id": "task_fixture_cancel", "trace_id": "trace_fixture_cancel"}),
        ("stage", {"stage": "received", "message": "已收到请求"}),
        ("route", {"mode": "chat"}),
        ("final", {"success": True, "mode": "chat", "answer": "任务已取消", "interrupted": True, "task": {"task_id": "task_fixture_cancel", "status": "cancelled"}}),
        ("done", {"success": True, "mode": "chat", "answer": "任务已取消", "interrupted": True, "task": {"task_id": "task_fixture_cancel", "status": "cancelled"}}),
    ],
    "chat-background.sse": [
        ("start", {"message": "生成研究报告", "task_id": "task_fixture_background", "trace_id": "trace_fixture_background"}),
        ("stage", {"stage": "received", "message": "已收到请求"}),
        ("stage", {"stage": "queued", "message": "任务已进入后台队列"}),
        ("final", {"success": True, "mode": "background", "answer": "任务已进入后台队列", "background_task": {"run_id": "run_fixture_background", "status": "queued"}}),
        ("done", {"success": True, "mode": "background", "answer": "任务已进入后台队列", "background_task": {"run_id": "run_fixture_background", "status": "queued"}}),
    ],
}


def export_sse_fixtures(output_root: Path = SSE_OUTPUT_ROOT) -> dict[str, list[str]]:
    output_root.mkdir(parents=True, exist_ok=True)
    sequences: dict[str, list[str]] = {}
    for name, events in SSE_FIXTURES.items():
        output_root.joinpath(name).write_text(
            "".join(_sse_event(event, payload) for event, payload in events),
            encoding="utf-8",
        )
        sequences[name] = [event for event, _payload in events]
    manifest = {
        "schema_version": 1,
        "endpoint": "/api/chat/stream",
        "media_type": "text/event-stream",
        "response_headers": {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Task-ID": "dynamic task identifier",
        },
        "heartbeat": {"event": "heartbeat", "interval_seconds": 2, "only_while_waiting": True},
        "connection_close": "after_terminal_done_event",
        "fixtures": {
            name: {"event_sequence": sequence, "terminal_event": "done"}
            for name, sequence in sequences.items()
        },
    }
    output_root.joinpath("manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return sequences


class _CapturingCursor:
    def __init__(self, connection: "_CapturingConnection") -> None:
        self.connection = connection

    def __enter__(self) -> "_CapturingCursor":
        return self

    def __exit__(self, *_args) -> None:
        return None

    def execute(self, statement: str, params=None) -> None:
        self.connection.executed.append((str(statement).strip(), params))

    def fetchall(self) -> list[tuple[int]]:
        return []


class _CapturingConnection:
    def __init__(self) -> None:
        self.autocommit = True
        self.executed: list[tuple[str, Any]] = []

    def cursor(self) -> _CapturingCursor:
        return _CapturingCursor(self)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None


def _capture_bootstrap_ddl() -> list[str]:
    connection = _CapturingConnection()
    infrastructure = Infrastructure.__new__(Infrastructure)
    infrastructure._pg = connection
    infrastructure._init_pg_schema()
    return [
        statement
        for statement, params in connection.executed
        if params is None and not statement.upper().startswith("SELECT ")
    ]


def export_database_baseline(output_root: Path = DATABASE_OUTPUT_ROOT) -> dict[str, Any]:
    statements = _capture_bootstrap_ddl()
    ddl = ";\n\n".join(statement.rstrip(";") for statement in statements) + ";\n"
    tables = sorted(
        set(re.findall(r"CREATE TABLE IF NOT EXISTS\s+([a-zA-Z_][a-zA-Z0-9_]*)", ddl, re.I))
    )
    manifest = {
        "schema_version": 1,
        "python_migration_version": CHECKPOINT_DEFAULT_MIGRATION.version,
        "statement_count": len(statements),
        "sha256": hashlib.sha256(ddl.encode("utf-8")).hexdigest(),
        "tables": tables,
        "single_writer_m0_m1": "python-runtime",
        "checkpoint_version_column": "agent_checkpoints.checkpoint_version",
        "checkpoint_version_default": "graph-runtime-v1",
    }
    output_root.mkdir(parents=True, exist_ok=True)
    output_root.joinpath("python-bootstrap.sql").write_text(ddl, encoding="utf-8")
    output_root.joinpath("manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


SHADOW_CASES = [
    {"name": "success", "input": "  Analyze Agent Runtime  ", "provider_plan": ["completed"], "max_attempts": 1, "expected_status": "completed", "expected_provider_calls": 1},
    {"name": "safe_retry_success", "input": "Analyze Agent Runtime", "provider_plan": ["safe_to_retry", "completed"], "max_attempts": 2, "expected_status": "completed", "expected_provider_calls": 2},
    {"name": "safe_retry_exhausted", "input": "Analyze Agent Runtime", "provider_plan": ["safe_to_retry", "safe_to_retry"], "max_attempts": 2, "expected_status": "failed", "expected_provider_calls": 2},
    {"name": "non_retryable_failure", "input": "Analyze Agent Runtime", "provider_plan": ["failed"], "max_attempts": 2, "expected_status": "failed", "expected_provider_calls": 1},
    {"name": "unknown_outcome", "input": "Analyze Agent Runtime", "provider_plan": ["unknown"], "max_attempts": 2, "expected_status": "interrupted", "expected_provider_calls": 1},
    {"name": "cancel_before_start", "input": "Analyze Agent Runtime", "provider_plan": [], "cancel_before_start": True, "max_attempts": 1, "expected_status": "cancelled", "expected_provider_calls": 0},
    {"name": "empty_input", "input": "   ", "provider_plan": [], "max_attempts": 1, "expected_status": "failed", "expected_provider_calls": 0},
    {"name": "resume_pending", "input": "Analyze Agent Runtime", "provider_plan": ["completed"], "resume_mode": "PENDING", "max_attempts": 1, "expected_status": "completed", "expected_provider_calls": 1},
    {"name": "resume_running_safe", "input": "Analyze Agent Runtime", "provider_plan": ["completed"], "resume_mode": "RUNNING_SAFE", "max_attempts": 2, "expected_status": "completed", "expected_provider_calls": 1},
    {"name": "resume_done_skip", "input": "Analyze Agent Runtime", "provider_plan": [], "resume_mode": "DONE_SKIP", "max_attempts": 1, "expected_status": "completed", "expected_provider_calls": 0},
]


def export_shadow_contract(
    output_root: Path = SHADOW_OUTPUT_ROOT,
    checkpoint_root: Path = CHECKPOINT_V2_OUTPUT_ROOT,
) -> dict[str, Any]:
    graph = TaskGraph([
        GraphNode("validate_and_normalize", "Validate and normalize", "java.pure"),
        GraphNode("generate_analysis", "Generate analysis", "python.ai", depends_on=["validate_and_normalize"]),
        GraphNode("finalize_result", "Finalize result", "java.transactional", depends_on=["generate_analysis"]),
    ])
    contract = {
        "schema_version": 1,
        "capability": "simple_analysis",
        "provider": "fake_or_recorded_only",
        "production_side_effects": 0,
        "topological_order": [node for level in graph.topological_levels() for node in level],
        "cases": SHADOW_CASES,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    output_root.joinpath("simple-analysis.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    checkpoint = {
        "attempts": {
            "finalize_result": 1,
            "generate_analysis": 1,
            "validate_and_normalize": 1,
        },
        "capability": "simple_analysis",
        "checkpoint_version": "graph-runtime-v2",
        "node_statuses": {
            "finalize_result": "done",
            "generate_analysis": "done",
            "validate_and_normalize": "done",
        },
        "normalized_input": "analyze agent runtime",
        "output": "recorded analysis",
        "run_status": "completed",
    }
    canonical_json = json.dumps(
        checkpoint,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    golden = {
        "schema_version": 1,
        "canonical_json": canonical_json,
        "sha256": hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
        "value": checkpoint,
    }
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.joinpath("simple-analysis.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return contract


if __name__ == "__main__":
    checkpoints = export_checkpoint_fixtures()
    sse = export_sse_fixtures()
    database = export_database_baseline()
    shadow = export_shadow_contract()
    print(
        "RUNTIME_CONTRACT_BASELINE_OK "
        f"checkpoints={len(checkpoints)} sse={len(sse)} tables={len(database['tables'])} "
        f"shadow_cases={len(shadow['cases'])}"
    )
