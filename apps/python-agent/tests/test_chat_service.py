from __future__ import annotations

import inspect

from internal.agent.agent import ReActStep, Response
from internal.handler.handler import _capability_diagnostics, _response_to_dict
from internal.services import ChatCommand, ChatService


class FakeAgent:
    def __init__(self):
        self.calls = []

    def process_with_options(self, message, options):
        self.calls.append(("sync", message, options, None))
        return Response(
            query=message,
            answer="service-answer",
            mode="tool",
            steps=[ReActStep(type="Action", content="call", tool="get_time")],
            tool_call={"tool_name": "get_time", "success": True},
            usage={"input_tokens": 4, "output_tokens": 2},
        )

    def process_with_options_stream(self, message, options, on_token):
        self.calls.append(("stream", message, options, on_token))
        on_token("service-token")
        return Response(query=message, answer="service-token", mode="chat")


def test_chat_service_preserves_command_options_and_records_usage():
    agent = FakeAgent()
    recorded = []
    service = ChatService(agent, usage_recorder=lambda user_id, data: recorded.append((user_id, data)))
    context = [{"kind": "image", "filename": "fixture.png", "answer": "fixture"}]
    command = ChatCommand(
        message="contract-query",
        user_id="user-contract",
        session_id="session-contract",
        use_rag=True,
        use_web=True,
        selected_tools=["get_time"],
        explicit=True,
        intent_override="tool",
        intent_override_note="contract",
        multimodal_context=context,
        runtime_task_id="task-contract",
    )

    data = service.process(command)

    call_kind, message, options, _callback = agent.calls[0]
    assert call_kind == "sync"
    assert message == "contract-query"
    assert options.user_id == "user-contract"
    assert options.session_id == "session-contract"
    assert options.use_rag is True
    assert options.use_web is True
    assert options.selected_tools == ["get_time"]
    assert options.explicit is True
    assert options.intent_override == "tool"
    assert options.intent_override_note == "contract"
    assert len(options.multimodal_context) == 1
    assert options.multimodal_context[0]["kind"] == "image"
    assert options.multimodal_context[0]["filename"] == "fixture.png"
    assert options.multimodal_context[0]["answer"] == "fixture"
    assert options.runtime_task_id == "task-contract"
    assert data["answer"] == "service-answer"
    assert data["tool_call"]["tool_name"] == "get_time"
    assert recorded == [("user-contract", data)]


def test_chat_service_stream_preserves_callback_and_response_shape():
    agent = FakeAgent()
    recorded = []
    tokens = []
    service = ChatService(agent, usage_recorder=lambda user_id, data: recorded.append((user_id, data)))

    data = service.process_stream(ChatCommand(message="stream-query", user_id="stream-user"), tokens.append)

    assert tokens == ["service-token"]
    assert agent.calls[0][0] == "stream"
    assert data["query"] == "stream-query"
    assert data["answer"] == "service-token"
    assert recorded == [("stream-user", data)]


def test_handler_compat_serializer_delegates_without_shape_changes():
    response = Response(
        query="q",
        answer="a",
        mode="react",
        task={"task_id": "task-1"},
        intent_result={"confidence": 0.9},
        skill_traces=[{"id": "skill-1"}],
    )

    assert _response_to_dict(response) == ChatService.response_to_dict(response)


def test_chat_service_has_no_fastapi_dependency():
    source = inspect.getsource(inspect.getmodule(ChatService))
    assert "from fastapi" not in source
    assert "import fastapi" not in source


def test_chat_command_repairs_legacy_document_kind_and_deduplicates_context():
    command = ChatCommand(
        message="比较两个附件",
        multimodal_context=[
            {"kind": "image", "filename": "report.pdf", "answer": "旧解析", "artifact_id": "a-1"},
            {"kind": "document", "filename": "report.pdf", "answer": "新解析", "artifact_id": "a-1"},
            {"kind": "image", "filename": "chart.png", "answer": "图表", "artifact_id": "a-2"},
        ],
    )

    options = command.to_options()

    assert [item["artifact_id"] for item in options.multimodal_context] == ["a-1", "a-2"]
    assert options.multimodal_context[0]["kind"] == "document"
    assert options.multimodal_context[0]["answer"] == "新解析"


def test_capability_diagnostics_compare_requested_and_executed_routes():
    command = ChatCommand(
        message="比较两份简历",
        use_rag=True,
        use_web=True,
        multimodal_context=[{"kind": "image", "filename": "candidate.png", "answer": "候选人经历"}],
    )
    diagnostics = _capability_diagnostics(command, {
        "mode": "hybrid",
        "rag_diagnostics": {
            "knowledge_result_available": True,
            "web_result_available": False,
        },
        "tool_call": {"tool_name": "search_web", "success": False},
    })

    assert diagnostics["requested_routes"] == ["attachments", "knowledge_base", "web"]
    assert diagnostics["executed_routes"] == ["attachments", "knowledge_base", "web"]
    assert diagnostics["degraded_routes"] == ["web"]
    assert diagnostics["context_fusion_expected"] is True
    assert diagnostics["context_fusion_executed"] is True
