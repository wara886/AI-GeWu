from __future__ import annotations

import pytest

from internal.runtime import (
    GraphCallResult,
    GraphCheckpointError,
    GraphNode,
    GraphRuntime,
    NodeStatus,
    ReadOnlyGraphRecovery,
    TaskGraph,
    node_input_hash,
    result_receipt,
    tool_executor_version,
)
from internal.tools.tools import Tool, ToolExecutor


def _checkpoint(tools, done: GraphNode, pending: GraphNode):
    tool_map = {tool.name: tool for tool in tools}
    version = tool_executor_version(tool_map, [done.executor, pending.executor])
    done.input_hash = node_input_hash(done, {}, version)
    graph = TaskGraph([done, pending])
    return GraphRuntime(
        graph,
        lambda *_: GraphCallResult(True, payload="unused"),
        executor_version=version,
    ).checkpoint()


def test_read_only_recovery_executes_only_pending_node_and_resolves_upstream():
    calls = []
    captured = {}

    def list_documents(_args):
        calls.append("list_documents")
        return "doc-1"

    def read_document(args):
        calls.append("read_document")
        captured.update(args)
        return "document body"

    tools = [
        Tool("list_documents", "List", [], list_documents),
        Tool("read_document", "Read", [{"name": "document_id", "type": "string"}], read_document),
    ]
    done = GraphNode(
        "list",
        "List",
        "list_documents",
        status=NodeStatus.DONE,
        result="doc-1",
        attempt_count=1,
        receipt=result_receipt("doc-1"),
    )
    pending = GraphNode(
        "read",
        "Read",
        "read_document",
        params={"document_id": "{{upstream.list}}"},
        depends_on=["list"],
    )
    checkpoint = _checkpoint(tools, done, pending)

    result = ReadOnlyGraphRecovery(ToolExecutor(tools)).execute(checkpoint)

    assert result.completed is True
    assert calls == ["read_document"]
    assert captured == {"document_id": "doc-1"}
    assert "document body" in result.observations


def test_read_only_recovery_rejects_non_whitelisted_executor():
    tool = Tool("exec_command", "Execute", [], lambda _args: "ran", side_effecting=True)
    node = GraphNode("exec", "Execute", "exec_command", status=NodeStatus.PENDING, side_effecting=True)
    version = tool_executor_version({tool.name: tool}, [tool.name])
    checkpoint = GraphRuntime(TaskGraph([node]), lambda *_: GraphCallResult(True), executor_version=version).checkpoint()

    with pytest.raises(GraphCheckpointError, match="non-read-only"):
        ReadOnlyGraphRecovery(ToolExecutor([tool])).execute(checkpoint)


def test_read_only_recovery_rejects_side_effect_flag_even_for_allowed_name():
    tool = Tool("read_document", "Read", [], lambda _args: "body", side_effecting=True)
    node = GraphNode("read", "Read", "read_document", side_effecting=True)
    version = tool_executor_version({tool.name: tool}, [tool.name])
    checkpoint = GraphRuntime(TaskGraph([node]), lambda *_: GraphCallResult(True), executor_version=version).checkpoint()

    with pytest.raises(GraphCheckpointError, match="side-effecting"):
        ReadOnlyGraphRecovery(ToolExecutor([tool])).execute(checkpoint)


def test_read_only_recovery_rejects_tool_schema_drift():
    original = Tool("rag_search", "Search", [{"name": "query", "type": "string"}], lambda _args: "old")
    node = GraphNode("search", "Search", "rag_search")
    version = tool_executor_version({original.name: original}, [original.name])
    checkpoint = GraphRuntime(TaskGraph([node]), lambda *_: GraphCallResult(True), executor_version=version).checkpoint()
    changed = Tool(
        "rag_search",
        "Search",
        [{"name": "query", "type": "string"}, {"name": "top_k", "type": "integer"}],
        lambda _args: "new",
    )

    with pytest.raises(GraphCheckpointError, match="executor version mismatch"):
        ReadOnlyGraphRecovery(ToolExecutor([changed])).execute(checkpoint)


def test_read_only_recovery_can_override_execution_without_mutating_tool_contract():
    calls = []

    def full_rag(_args):
        calls.append("full")
        return "generated answer"

    def retrieval_only(args):
        calls.append("retrieve")
        return GraphCallResult(True, payload=f"retrieved: {args['query']}")

    tool = Tool(
        "rag_search",
        "Search",
        [{"name": "query", "type": "string"}],
        full_rag,
    )
    node = GraphNode(
        "search",
        "Search",
        "rag_search",
        params={"query": "Docker"},
        depends_on=["ready"],
    )
    checkpoint = _checkpoint([tool], GraphNode(
        "ready",
        "Ready",
        "rag_search",
        params={"query": "seed"},
        status=NodeStatus.DONE,
        result="seed",
        attempt_count=1,
        receipt=result_receipt("seed"),
    ), node)
    result = ReadOnlyGraphRecovery(
        ToolExecutor([tool]),
        executor_overrides={"rag_search": retrieval_only},
    ).execute(checkpoint)

    assert result.completed is True
    assert calls == ["retrieve"]
    assert "retrieved: Docker" in result.observations
