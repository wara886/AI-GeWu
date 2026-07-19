from __future__ import annotations

from internal.agent.agent import Response
from internal.middleware import ContextDelegationMiddleware, MiddlewareChain
from internal.services import ChatCommand


def test_context_slots_have_stable_ownership_and_attachment_count():
    traces = []
    middleware = ContextDelegationMiddleware(traces.append)
    command = ChatCommand(
        message="inspect",
        user_id="alice",
        use_rag=True,
        multimodal_context=[{"kind": "image", "filename": "a.png"}],
    )

    data = MiddlewareChain([middleware]).execute(
        command,
        lambda context: {"mode": "chat", "usage": {"input_tokens": 1}},
    )

    assert data["mode"] == "chat"
    assert traces[0]["user_id"] == "alice"
    assert traces[0]["trace"][0]["stage"] == "context_delegated"
    slots = traces[0]["trace"][0]["slots"]
    assert slots["memory"]["owner"] == "UnifiedAgent"
    assert slots["rag"]["enabled"] is True
    assert slots["attachments"]["count"] == 1
    assert traces[0]["trace"][-1]["stage"] == "response_ready"


def test_middleware_order_is_before_then_reverse_after():
    events = []

    class Middleware:
        def __init__(self, name):
            self.name = name

        def before(self, context):
            events.append(f"before:{self.name}")

        def after(self, context, data):
            events.append(f"after:{self.name}")

    result = MiddlewareChain([Middleware("a"), Middleware("b")]).execute(
        ChatCommand(message="q"),
        lambda context: {"answer": "ok"},
    )

    assert result == {"answer": "ok"}
    assert events == ["before:a", "before:b", "after:b", "after:a"]


def test_chat_service_middleware_keeps_response_shape_and_stream_callback():
    from internal.services import ChatService

    class Agent:
        def process_with_options(self, message, options):
            return Response(query=message, answer="ok", mode="chat")

        def process_with_options_stream(self, message, options, on_token):
            on_token("ok")
            return Response(query=message, answer="ok", mode="chat")

    traces = []
    service = ChatService(Agent(), middlewares=[ContextDelegationMiddleware(traces.append)])
    data = service.process(ChatCommand(message="q", user_id="u"))
    streamed = []
    streamed_data = service.process_stream(ChatCommand(message="q", user_id="u"), streamed.append)

    assert set(data) == set(streamed_data)
    assert streamed == ["ok"]
    assert len(traces) == 2
