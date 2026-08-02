"""Application service for chat execution.

This module intentionally delegates to the existing UnifiedAgent. The first
migration step establishes a stable use-case boundary without changing routing,
RAG, memory, Skill, Runtime, or response semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

from internal.agent.agent import ChatOptions, Response, UnifiedAgent
from internal.domain import normalize_attachment_contexts


UsageRecorder = Callable[[str, Dict[str, Any]], None]

if TYPE_CHECKING:
    from internal.middleware.chat import ChatMiddleware


@dataclass(frozen=True)
class ChatCommand:
    """Transport-neutral input for one chat execution."""

    message: str
    user_id: str = "default_user"
    session_id: str = "default"
    use_rag: bool = False
    use_web: bool = False
    selected_tools: Optional[List[str]] = None
    explicit: bool = False
    intent_override: str = ""
    intent_override_note: str = ""
    multimodal_context: List[Dict[str, Any]] = field(default_factory=list)
    memory_mode: str = "persistent"
    selected_document_ids: List[str] = field(default_factory=list)
    runtime_task_id: str = ""
    parent_task_id: str = ""

    def to_options(self) -> ChatOptions:
        return ChatOptions(
            use_rag=self.use_rag,
            use_web=self.use_web,
            selected_tools=self.selected_tools,
            explicit=self.explicit,
            user_id=self.user_id,
            session_id=self.session_id,
            intent_override=self.intent_override,
            intent_override_note=self.intent_override_note,
            multimodal_context=normalize_attachment_contexts(self.multimodal_context),
            memory_mode="temporary" if self.memory_mode == "temporary" else "persistent",
            selected_document_ids=[
                str(item).strip()[:128]
                for item in self.selected_document_ids[:100]
                if str(item).strip()
            ],
            runtime_task_id=self.runtime_task_id,
            parent_task_id=self.parent_task_id,
        )


class ChatService:
    """Stable application boundary around the existing chat Agent."""

    def __init__(
        self,
        agent: UnifiedAgent,
        usage_recorder: Optional[UsageRecorder] = None,
        middlewares: Optional[List["ChatMiddleware"]] = None,
    ):
        self.agent = agent
        self.usage_recorder = usage_recorder
        self.middlewares = list(middlewares or [])

    def process(self, command: ChatCommand) -> Dict[str, Any]:
        def execute(_context):
            response = self.agent.process_with_options(command.message, command.to_options())
            return self._finish(command.user_id, response)

        return self._execute_with_middlewares(command, execute)

    def process_stream(self, command: ChatCommand, on_token) -> Dict[str, Any]:
        def execute(_context):
            response = self.agent.process_with_options_stream(command.message, command.to_options(), on_token)
            return self._finish(command.user_id, response)

        return self._execute_with_middlewares(command, execute)

    def _execute_with_middlewares(self, command: ChatCommand, handler) -> Dict[str, Any]:
        if not self.middlewares:
            return handler(None)
        from internal.middleware.chat import MiddlewareChain

        return MiddlewareChain(self.middlewares).execute(command, handler)

    def _finish(self, user_id: str, response: Response) -> Dict[str, Any]:
        data = self.response_to_dict(response)
        if self.usage_recorder:
            self.usage_recorder(user_id, data)
        return data

    @staticmethod
    def response_to_dict(resp: Response) -> Dict[str, Any]:
        return {
            "query": resp.query,
            "answer": resp.answer,
            "mode": resp.mode,
            "steps": [
                {
                    "type": step.type,
                    "content": step.content,
                    "tool": step.tool,
                    "params": step.params,
                }
                for step in resp.steps
            ],
            "tool_call": resp.tool_call,
            "search_results": resp.search_results,
            "rag_diagnostics": resp.rag_diagnostics,
            "task": resp.task,
            "extracted_info": resp.extracted_info,
            "short_term_count": resp.short_term_count,
            "long_term_count": resp.long_term_count,
            "preferences": resp.preferences,
            "conversation_summary": resp.conversation_summary,
            "conversation_compressed": resp.conversation_compressed,
            "intent_result": resp.intent_result,
            "skill_traces": resp.skill_traces,
            "usage": resp.usage,
            "interrupted": resp.interrupted,
            "success": resp.success,
        }
