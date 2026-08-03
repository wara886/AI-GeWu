from pathlib import Path
from types import SimpleNamespace

from internal.agent.agent import ChatOptions, UnifiedAgent
from internal.rag.rag import Engine
from internal.services.chat_service import ChatCommand
from internal.handler.handler import ChatRequest


def test_chat_command_preserves_memory_and_document_scope():
    command = ChatCommand(
        message="只看选中的资料",
        memory_mode="temporary",
        selected_document_ids=["doc-a", " ", "doc-b"],
        parent_task_id="task-clarify",
    )

    options = command.to_options()

    assert options.memory_mode == "temporary"
    assert options.selected_document_ids == ["doc-a", "doc-b"]
    assert options.parent_task_id == "task-clarify"


def test_parent_task_id_is_accepted_without_expanding_frozen_request_contract():
    request = ChatRequest(message="继续", parent_task_id="task-clarify")

    assert request.parent_task_id == "task-clarify"
    assert "parent_task_id" not in request.model_dump()


def test_rag_document_scope_filters_only_when_explicitly_selected():
    engine = object.__new__(Engine)
    engine._active_document_ids = {"doc-a"}
    engine._last_diagnostics = {}

    rows = [
        {"doc_id": "doc-a", "content": "allowed"},
        {"doc_id": "doc-b", "content": "excluded"},
        {"metadata": {"logical_source_id": "doc-a"}, "content": "allowed by metadata"},
    ]

    filtered = engine._filter_document_scope(rows)

    assert [row["content"] for row in filtered] == ["allowed", "allowed by metadata"]
    assert engine._last_diagnostics["document_scope"]["matched_result_count"] == 2


def test_rag_document_scope_is_unrestricted_when_selection_is_empty():
    engine = object.__new__(Engine)
    engine._active_document_ids = set()

    rows = [{"doc_id": "doc-a"}, {"doc_id": "doc-b"}]

    assert engine._filter_document_scope(rows) == rows


def test_temporary_memory_skips_memory_prefix():
    agent = object.__new__(UnifiedAgent)
    agent._request_local = SimpleNamespace(memory_mode="temporary")

    assert agent._build_memory_system_prefix("任意问题") == ""


def test_temporary_memory_ack_is_session_scoped():
    assert UnifiedAgent._temporary_memory_ack() == "已在当前会话中记住，关闭会话后不会保留。"


def test_selected_documents_keep_multi_topic_rag_on_scoped_standard_path():
    agent = object.__new__(UnifiedAgent)
    agent.inf = SimpleNamespace(load_recent_upload_doc_ids=lambda **_kwargs: [])
    agent._request_local = SimpleNamespace(selected_document_ids={"doc-a"}, user_id="alice")

    assert agent._standard_rag_should_handle_multi_topic("比较两份资料") is True


def test_attachment_context_upsert_is_scoped_by_tenant_and_session():
    source = (
        Path(__file__).parents[1]
        / "internal"
        / "infra"
        / "infra.py"
    ).read_text(encoding="utf-8")

    assert "PRIMARY KEY (user_id, session_id, attachment_id)" in source
    assert "ON CONFLICT (user_id, session_id, attachment_id)" in source
