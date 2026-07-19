"""Compatibility middleware chain for chat cross-cutting context.

The first step records ownership of context slots without moving their current
implementations out of UnifiedAgent. This makes later extraction observable
and keeps the public response and prompt unchanged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol

from internal.services.chat_service import ChatCommand


TraceRecorder = Callable[[Dict[str, Any]], None]


@dataclass
class ChatRequestContext:
    command: ChatCommand
    started_at: float = field(default_factory=time.monotonic)
    slots: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    trace: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.slots = {
            "memory": {"owner": "UnifiedAgent", "status": "delegated"},
            "rag": {"owner": "UnifiedAgent", "enabled": bool(self.command.use_rag), "status": "delegated"},
            "skills": {"owner": "UnifiedAgent", "status": "delegated"},
            "attachments": {
                "owner": "UnifiedAgent",
                "count": len(self.command.multimodal_context or []),
                "status": "delegated",
            },
            "usage": {"owner": "ChatService", "status": "pending"},
        }

    def mark(self, stage: str, **payload: Any) -> None:
        self.trace.append({"stage": stage, "at_ms": int((time.monotonic() - self.started_at) * 1000), **payload})


class ChatMiddleware(Protocol):
    def before(self, context: ChatRequestContext) -> None:
        ...

    def after(self, context: ChatRequestContext, data: Dict[str, Any]) -> None:
        ...


class ContextDelegationMiddleware:
    """Record current ownership without changing request or response data."""

    def __init__(self, recorder: Optional[TraceRecorder] = None):
        self.recorder = recorder

    def before(self, context: ChatRequestContext) -> None:
        context.mark("context_delegated", slots=context.slots)

    def after(self, context: ChatRequestContext, data: Dict[str, Any]) -> None:
        context.slots["usage"]["status"] = "recorded"
        context.mark(
            "response_ready",
            mode=str(data.get("mode") or "chat"),
            usage_keys=sorted((data.get("usage") or {}).keys()),
        )
        if self.recorder:
            self.recorder({"user_id": context.command.user_id, "trace": context.trace})


class MiddlewareChain:
    def __init__(self, middlewares: Iterable[ChatMiddleware] = ()):
        self.middlewares = list(middlewares)

    def execute(
        self,
        command: ChatCommand,
        handler: Callable[[ChatRequestContext], Dict[str, Any]],
    ) -> Dict[str, Any]:
        context = ChatRequestContext(command)
        for middleware in self.middlewares:
            middleware.before(context)
        data = handler(context)
        for middleware in reversed(self.middlewares):
            middleware.after(context, data)
        return data
