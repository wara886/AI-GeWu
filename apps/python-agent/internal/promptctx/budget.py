from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Tuple


@dataclass
class BudgetSection:
    key: str
    text: str
    kind: str
    priority: int
    required: bool = False
    order: int = 0


@dataclass
class BudgetResult:
    sections: List[BudgetSection]
    budget_tokens: int
    tokens_before: int
    tokens_after: int
    dropped: List[str] = field(default_factory=list)
    truncated: List[str] = field(default_factory=list)
    source_tokens_before: Dict[str, int] = field(default_factory=dict)
    source_tokens_after: Dict[str, int] = field(default_factory=dict)

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "budget_tokens": self.budget_tokens,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "trimmed_tokens": max(0, self.tokens_before - self.tokens_after),
            "dropped_sections": list(self.dropped),
            "truncated_sections": list(self.truncated),
            "source_tokens_before": dict(self.source_tokens_before),
            "source_tokens_after": dict(self.source_tokens_after),
        }


class ModelTokenCounter:
    """Tokenizer-first counter with a deterministic CJK-aware fallback."""

    def __init__(self, model: str = ""):
        self.model = str(model or "")
        self._encoding = None
        try:
            import tiktoken

            try:
                self._encoding = tiktoken.encoding_for_model(self.model)
            except Exception:
                self._encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._encoding = None

    def count(self, text: str) -> int:
        value = str(text or "")
        if self._encoding is not None:
            return len(self._encoding.encode(value))
        cjk = sum(1 for char in value if "\u4e00" <= char <= "\u9fff")
        return cjk + (max(0, len(value) - cjk) + 3) // 4

    def truncate(self, text: str, max_tokens: int) -> str:
        value = str(text or "")
        limit = max(0, int(max_tokens or 0))
        if self.count(value) <= limit:
            return value
        if limit <= 0:
            return ""
        if self._encoding is not None:
            encoded = self._encoding.encode(value)
            return self._encoding.decode(encoded[:limit]).rstrip()

        low, high = 0, len(value)
        while low < high:
            middle = (low + high + 1) // 2
            if self.count(value[:middle]) <= limit:
                low = middle
            else:
                high = middle - 1
        return value[:low].rstrip()


class TokenBudgetManager:
    """Apply one input-token budget across system, history and injected context."""

    def __init__(
        self,
        *,
        model: str = "",
        context_window_tokens: int = 32768,
        reserved_output_tokens: int = 4096,
        enabled: bool = True,
    ):
        self.counter = ModelTokenCounter(model)
        self.context_window_tokens = max(1024, int(context_window_tokens or 32768))
        self.reserved_output_tokens = max(256, int(reserved_output_tokens or 4096))
        self.enabled = bool(enabled)
        self._calibration_ratio = 1.0

    @property
    def input_budget(self) -> int:
        return max(512, self.context_window_tokens - self.reserved_output_tokens)

    @property
    def calibration_ratio(self) -> float:
        return self._calibration_ratio

    def count_text(self, text: str) -> int:
        return max(0, int(round(self.counter.count(text) * self._calibration_ratio)))

    def truncate_text(self, text: str, max_tokens: int) -> str:
        raw_limit = max(1, int(max_tokens / max(self._calibration_ratio, 0.25)))
        return self.counter.truncate(text, raw_limit)

    def fit(self, sections: Iterable[BudgetSection], *, budget_tokens: int = 0) -> BudgetResult:
        values = [
            BudgetSection(
                key=str(item.key),
                text=str(item.text or ""),
                kind=str(item.kind or "other"),
                priority=int(item.priority),
                required=bool(item.required),
                order=int(item.order),
            )
            for item in sections
            if str(item.text or "").strip()
        ]
        budget = max(1, int(budget_tokens or self.input_budget))
        source_before = self._source_totals(values)
        tokens_before = sum(self.count_text(item.text) for item in values)
        if not self.enabled or tokens_before <= budget:
            return BudgetResult(
                sections=values,
                budget_tokens=budget,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                source_tokens_before=source_before,
                source_tokens_after=source_before,
            )

        required = [item for item in values if item.required]
        optional = [item for item in values if not item.required]
        kept: List[BudgetSection] = []
        truncated: List[str] = []
        dropped: List[str] = []

        required_tokens = sum(self.count_text(item.text) for item in required)
        if required and required_tokens > budget:
            weights = [max(1, self.count_text(item.text)) for item in required]
            remaining = budget
            for index, (item, weight) in enumerate(zip(required, weights)):
                remaining_items = len(required) - index
                remaining_weight = sum(weights[index:])
                if remaining_items == 1:
                    allocation = remaining
                else:
                    fair_share = max(1, int(remaining * weight / max(1, remaining_weight)))
                    allocation = min(fair_share, max(1, remaining - (remaining_items - 1)))
                text = self.truncate_text(item.text, allocation)
                kept.append(BudgetSection(**{**item.__dict__, "text": text}))
                remaining -= self.count_text(text)
                if text != item.text:
                    truncated.append(item.key)
        else:
            kept.extend(required)
            remaining = budget - required_tokens
            # Newer sections win ties so recent messages survive before old history.
            for item in sorted(optional, key=lambda value: (value.priority, -value.order)):
                item_tokens = self.count_text(item.text)
                if item_tokens <= remaining:
                    kept.append(item)
                    remaining -= item_tokens
                else:
                    dropped.append(item.key)

        kept_keys = {item.key for item in kept}
        dropped.extend(item.key for item in values if item.key not in kept_keys and item.key not in dropped)
        kept.sort(key=lambda item: item.order)
        tokens_after = sum(self.count_text(item.text) for item in kept)
        return BudgetResult(
            sections=kept,
            budget_tokens=budget,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            dropped=dropped,
            truncated=truncated,
            source_tokens_before=source_before,
            source_tokens_after=self._source_totals(kept),
        )

    def prepare_chat(
        self,
        system_prompt: str,
        messages: Sequence[Any],
        *,
        budget_tokens: int = 0,
    ) -> Tuple[str, List[Tuple[str, str]], Dict[str, Any]]:
        sections = [
            BudgetSection(
                key="system",
                text=str(system_prompt or ""),
                kind=self.classify(str(system_prompt or ""), default="system"),
                priority=0,
                required=True,
                order=0,
            )
        ]
        last_index = len(messages) - 1
        for index, message in enumerate(messages):
            role = str(getattr(message, "role", "user") or "user")
            content = str(getattr(message, "content", "") or "")
            age = last_index - index
            sections.append(BudgetSection(
                key=f"message:{index}",
                text=content,
                kind=self.classify(content, default="recent_messages" if age <= 3 else "history"),
                priority=1 if age <= 3 else 3,
                required=index == last_index,
                order=index + 1,
            ))

        result = self.fit(sections, budget_tokens=budget_tokens)
        by_key = {item.key: item for item in result.sections}
        bounded_system = by_key.get("system")
        bounded_messages: List[Tuple[str, str]] = []
        for index, message in enumerate(messages):
            section = by_key.get(f"message:{index}")
            if section is not None:
                bounded_messages.append((str(getattr(message, "role", "user") or "user"), section.text))
        diagnostics = result.diagnostics()
        diagnostics["calibration_ratio"] = round(self._calibration_ratio, 4)
        return bounded_system.text if bounded_system else "", bounded_messages, diagnostics

    def calibrate(self, estimated_tokens: int, actual_tokens: int) -> float:
        estimated = max(1, int(estimated_tokens or 0))
        actual = max(0, int(actual_tokens or 0))
        if actual <= 0:
            return self._calibration_ratio
        observed = min(4.0, max(0.25, actual / estimated))
        self._calibration_ratio = self._calibration_ratio * 0.8 + observed * 0.2
        return self._calibration_ratio

    @staticmethod
    def classify(text: str, *, default: str = "other") -> str:
        value = str(text or "").lower()
        if "conversation_summary" in value:
            return "rolling_summary"
        if "multimodal_context" in value or "attachment" in value or "附件" in value:
            return "attachments"
        if "【相关回忆】" in text or "【用户画像】" in text:
            return "long_term_memory"
        if "【任务规划】" in text or "【任务记忆】" in text:
            return "runtime_state"
        if "【可用工具】" in text or "tool schema" in value:
            return "tool_schema"
        if "skill" in value and ("instruction" in value or "技能" in text):
            return "skill"
        if "检索证据" in text or "参考资料" in text or "rag" in value:
            return "retrieval"
        return default

    def _source_totals(self, sections: Iterable[BudgetSection]) -> Dict[str, int]:
        totals: Dict[str, int] = {}
        for item in sections:
            totals[item.kind] = totals.get(item.kind, 0) + self.count_text(item.text)
        return totals
