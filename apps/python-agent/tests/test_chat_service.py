from __future__ import annotations

import inspect

from internal.agent.agent import ReActStep, Response
from internal.handler.handler import _response_to_dict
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
    assert options.multimodal_context == context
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
