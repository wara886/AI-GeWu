from __future__ import annotations

import hashlib
import json
import re
import threading
from typing import Any, Callable, Dict, Iterable, Optional

from .graph import (
    GraphCallResult,
    GraphCheckpointError,
    GraphExecutionResult,
    GraphRuntime,
    GraphRuntimeConfig,
)


READ_ONLY_EXECUTORS = frozenset({
    "rag_search",
    "search_web",
    "list_documents",
    "read_document",
})


def tool_executor_version(tools: Dict[str, Any], executor_names: Iterable[str]) -> str:
    definitions = []
    for name in sorted({str(item or "") for item in executor_names if str(item or "")}):
        tool = tools.get(name)
        if tool is None:
            definitions.append({"name": name, "missing": True})
            continue
        definitions.append({
            "name": name,
            "description": str(getattr(tool, "description", "") or ""),
            "params": list(getattr(tool, "params", []) or []),
            "available": bool(getattr(tool, "available", True)),
            "side_effecting": bool(getattr(tool, "side_effecting", False)),
            "is_mcp": bool(getattr(tool, "is_mcp", False)),
        })
    encoded = json.dumps(
        definitions,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return "agent-tools-v1:" + hashlib.sha256(encoded).hexdigest()[:20]


def _resolve_params(params: Dict[str, Any], upstream: Dict[str, str]) -> Dict[str, Any]:
    pattern = re.compile(r"\{\{upstream\.([A-Za-z0-9_.-]+)\}\}")
    resolved: Dict[str, Any] = {}
    for key, value in (params or {}).items():
        if isinstance(value, str):
            resolved[str(key)] = pattern.sub(lambda match: upstream.get(match.group(1), ""), value)
        else:
            resolved[str(key)] = value
    return resolved


class ReadOnlyGraphRecovery:
    """Opt-in checkpoint recovery restricted to explicitly read-only tools."""

    def __init__(
        self,
        tool_executor: Any,
        *,
        allowed_executors: Iterable[str] = READ_ONLY_EXECUTORS,
        prepare_context: Optional[Callable[[], None]] = None,
        executor_overrides: Optional[Dict[str, Callable[[Dict[str, Any]], GraphCallResult]]] = None,
    ):
        self.tool_executor = tool_executor
        self.allowed_executors = frozenset(str(item) for item in allowed_executors)
        self.prepare_context = prepare_context
        self.executor_overrides = dict(executor_overrides or {})

    def execute(
        self,
        checkpoint: Dict[str, Any],
        *,
        config: Optional[GraphRuntimeConfig] = None,
        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        on_snapshot: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> GraphExecutionResult:
        graph_state = checkpoint.get("graph") if isinstance(checkpoint, dict) else None
        if not isinstance(graph_state, dict):
            raise GraphCheckpointError("graph checkpoint is missing graph state")
        nodes = graph_state.get("nodes") or []
        executor_names = {str(item.get("executor") or "") for item in nodes if isinstance(item, dict)}
        blocked = sorted(name for name in executor_names if name not in self.allowed_executors)
        if blocked:
            raise GraphCheckpointError("checkpoint contains non-read-only executors: " + ", ".join(blocked))
        tools = getattr(self.tool_executor, "_tool_map", {})
        for name in sorted(executor_names):
            tool = tools.get(name)
            if tool is None:
                raise GraphCheckpointError(f"checkpoint executor is unavailable: {name}")
            if bool(getattr(tool, "side_effecting", False)):
                raise GraphCheckpointError(f"checkpoint executor is side-effecting: {name}")
            if not bool(getattr(tool, "available", True)):
                raise GraphCheckpointError(f"checkpoint executor is disabled: {name}")
        expected_version = tool_executor_version(tools, executor_names)

        def execute_node(node, upstream, _cancel_event):
            if self.prepare_context is not None:
                self.prepare_context()
            params = _resolve_params(node.params, upstream)
            override = self.executor_overrides.get(node.executor)
            if override is not None:
                result = override(params)
                if not isinstance(result, GraphCallResult):
                    raise TypeError(f"recovery override must return GraphCallResult: {node.executor}")
                return result
            result = self.tool_executor.call_structured(node.executor, params).to_call_result()
            return GraphCallResult(
                success=result.success,
                payload=result.content,
                error=str(result.error or ""),
                retryable=bool(result.retryable),
            )

        runtime = GraphRuntime.from_checkpoint(
            checkpoint,
            execute_node,
            expected_executor_version=expected_version,
            config=config or GraphRuntimeConfig(max_attempts=1),
            on_event=on_event,
            on_snapshot=on_snapshot,
            cancel_event=cancel_event,
        )
        return runtime.execute()
