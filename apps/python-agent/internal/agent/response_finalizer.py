"""Pure response metadata finalization for Agent results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


@dataclass(frozen=True)
class ResponseFinalizationContext:
    short_term_count: int
    long_term_count: int
    preferences: Dict[str, Any]
    conversation_summary: Any
    conversation_compressed: bool
    learning_plan_sources: List[Dict[str, Any]] = field(default_factory=list)
    learning_plan_diagnostics: Dict[str, Any] = field(default_factory=dict)
    skill_traces: List[Dict[str, Any]] = field(default_factory=list)
    current_usage: Dict[str, Any] = field(default_factory=dict)


class ResponseMetadataFinalizer:
    def __init__(self, token_estimator: Callable[[List[Dict[str, str]]], int]) -> None:
        self.token_estimator = token_estimator

    def finalize(self, response: Any, context: ResponseFinalizationContext) -> Any:
        response.short_term_count = max(0, int(context.short_term_count or 0))
        response.long_term_count = max(0, int(context.long_term_count or 0))
        response.preferences = dict(context.preferences or {})

        summary = context.conversation_summary
        summary_text = str(getattr(summary, "text", "") or "")
        response.conversation_summary = summary_text
        response.conversation_compressed = bool(context.conversation_compressed)

        if response.mode == "learning_plan" and context.learning_plan_sources:
            response.search_results = list(context.learning_plan_sources)
            diagnostics = dict(context.learning_plan_diagnostics or {})
            diagnostics.setdefault("status", "ok")
            diagnostics["result_count"] = len(context.learning_plan_sources)
            diagnostics["answer_source"] = "knowledge_base"
            diagnostics["answer_source_label"] = "知识库辅助生成"
            diagnostics["fallback_to_chat"] = False
            response.rag_diagnostics = diagnostics

        response.skill_traces = list(context.skill_traces or [])
        response.usage = dict(context.current_usage or {})
        self._merge_diagnostic_usage(response)
        compressed = bool(context.conversation_compressed)
        response.usage.update({
            "summary_tokens": self.token_estimator([
                {"role": "system", "content": summary_text}
            ]) if summary_text else 0,
            "summary_version": int(getattr(summary, "version", 0) or 0),
            "compression_count": int(getattr(summary, "compression_count", 0) or 0),
            "compression_count_total": int(getattr(summary, "compression_count", 0) or 0),
            "compressed_this_request": compressed,
            "compression_trigger_reason": str(
                getattr(summary, "last_trigger_reason", "") or ""
            ) if compressed else "",
            "compressed_message_count": int(
                getattr(summary, "last_compressed_messages", 0) or 0
            ) if compressed else 0,
            "compression_tokens_before": int(
                getattr(summary, "last_tokens_before", 0) or 0
            ) if compressed else 0,
            "compression_tokens_after": int(
                getattr(summary, "last_tokens_after", 0) or 0
            ) if compressed else 0,
        })
        return response

    @staticmethod
    def _merge_diagnostic_usage(response: Any) -> None:
        diagnostic_components = (
            response.rag_diagnostics.get("usage_components", {})
            if isinstance(response.rag_diagnostics, dict)
            else {}
        )
        if not isinstance(diagnostic_components, dict) or not diagnostic_components:
            return
        response_components = response.usage.setdefault("components", {})
        for name, diagnostic_row in diagnostic_components.items():
            if not isinstance(diagnostic_row, dict) or name in response_components:
                continue
            response_components[name] = dict(diagnostic_row)
            response.usage["estimated_cost"] = round(
                float(response.usage.get("estimated_cost") or 0.0)
                + float(diagnostic_row.get("estimated_cost") or 0.0),
                8,
            )
