# Schema-driven runtime context assembly, aligned with the Go promptctx package.
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol

from internal.promptctx.budget import BudgetSection, ModelTokenCounter, TokenBudgetManager
from internal.sandbox import policy_snapshot


class SlotKind(str, Enum):
    PROFILE = "profile"
    PLANNER = "planner"
    TASK_MEMORY = "task_memory"
    TOOL_STATE = "tool_state"
    CONSTRAINTS = "constraints"
    RECALL = "recall_memory"


@dataclass
class SlotFilter:
    categories: List[str] = field(default_factory=list)
    require_tags: List[str] = field(default_factory=list)
    min_score: float = 0.0
    top_k: int = 0
    max_age_hours: int = 0
    token_budget: int = 0


@dataclass
class Slot:
    kind: SlotKind
    required: bool = False
    filter: SlotFilter = field(default_factory=SlotFilter)
    template: str = ""


@dataclass
class ContextItem:
    text: str
    score: float = 0.0
    source: str = ""
    meta: Dict[str, str] = field(default_factory=dict)


@dataclass
class FilledSlot:
    kind: SlotKind
    items: List[ContextItem] = field(default_factory=list)
    skipped: bool = False
    reason: str = ""
    budget: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeContextSchema:
    mode: str
    slots: List[Slot]


@dataclass
class RuntimeContext:
    schema: RuntimeContextSchema
    filled: List[FilledSlot] = field(default_factory=list)
    trace: List[str] = field(default_factory=list)
    budget_diagnostics: Dict[str, Any] = field(default_factory=dict)

    def slot_by_kind(self, kind: SlotKind) -> Optional[FilledSlot]:
        for slot in self.filled:
            if slot.kind == kind:
                return slot
        return None

    def render(self) -> str:
        sections: List[str] = []
        for slot in self.filled:
            if slot.skipped or not slot.items:
                continue
            rendered = _render_slot(slot)
            if rendered:
                sections.append(rendered)
        return "\n\n".join(sections)


@dataclass
class ContextQuery:
    text: str
    mode: str = "chat"
    task_id: str = ""
    user_id: str = "default_user"
    embedding: Optional[List[float]] = None


class ContextSource(Protocol):
    def source_id(self) -> str:
        ...

    def supports(self, kind: SlotKind) -> bool:
        ...

    def fetch(self, slot: Slot, query: ContextQuery) -> List[ContextItem]:
        ...


class SourceRegistry:
    def __init__(self):
        self._lock = threading.RLock()
        self._sources: Dict[SlotKind, List[ContextSource]] = {}

    def register(self, source: ContextSource):
        with self._lock:
            for kind in SlotKind:
                if source.supports(kind):
                    self._sources.setdefault(kind, []).append(source)

    def for_kind(self, kind: SlotKind) -> List[ContextSource]:
        with self._lock:
            return list(self._sources.get(kind, []))


class ContextAssembler:
    def __init__(
        self,
        schemas: Optional[Dict[str, RuntimeContextSchema]] = None,
        registry: Optional[SourceRegistry] = None,
        global_limit: int = 2400,
        token_counter: Optional[ModelTokenCounter] = None,
    ):
        self.schemas = schemas or default_schemas()
        self.registry = registry or SourceRegistry()
        self.global_limit = global_limit
        self.token_counter = token_counter or ModelTokenCounter()
        self.budget_manager = TokenBudgetManager()
        self.budget_manager.counter = self.token_counter

    def assemble(self, query: ContextQuery) -> RuntimeContext:
        schema = self.schemas.get(query.mode) or self.schemas["chat"]
        filled: List[Optional[FilledSlot]] = [None] * len(schema.slots)
        threads: List[threading.Thread] = []

        def fill(index: int, slot: Slot):
            filled[index] = self._fill_slot(slot, query)

        for idx, slot in enumerate(schema.slots):
            thread = threading.Thread(target=fill, args=(idx, slot), daemon=True)
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()

        rc = RuntimeContext(schema=schema, filled=[slot for slot in filled if slot is not None])
        self._apply_global_budget(rc)
        return rc

    def _fill_slot(self, slot: Slot, query: ContextQuery) -> FilledSlot:
        sources = self.registry.for_kind(slot.kind)
        if not sources:
            return FilledSlot(kind=slot.kind, skipped=not slot.required, reason="no source registered")

        items: List[ContextItem] = []
        for source in sources:
            try:
                items.extend(source.fetch(slot, query))
            except Exception as exc:
                return FilledSlot(kind=slot.kind, skipped=not slot.required, reason=str(exc))

        if not items:
            return FilledSlot(kind=slot.kind, skipped=not slot.required, reason="source returned empty")

        if slot.filter.min_score > 0:
            items = [item for item in items if item.score >= slot.filter.min_score or item.score == 0]
        if slot.filter.top_k > 0:
            items = items[: slot.filter.top_k]
        budget_diagnostics: Dict[str, Any] = {}
        if slot.filter.token_budget > 0:
            sections = [
                BudgetSection(
                    key=str(index),
                    text=item.text,
                    kind=slot.kind.value,
                    priority=0,
                    required=slot.required,
                    order=index,
                )
                for index, item in enumerate(items)
            ]
            result = self.budget_manager.fit(sections, budget_tokens=slot.filter.token_budget)
            kept = {int(section.key): section.text for section in result.sections}
            items = [
                ContextItem(
                    text=kept[index],
                    score=item.score,
                    source=item.source,
                    meta=dict(item.meta),
                )
                for index, item in enumerate(items)
                if index in kept and kept[index].strip()
            ]
            budget_diagnostics = result.diagnostics()

        return FilledSlot(
            kind=slot.kind,
            items=items,
            skipped=not items and not slot.required,
            budget=budget_diagnostics,
        )

    def _apply_global_budget(self, rc: RuntimeContext):
        sections: List[BudgetSection] = []
        slot_required: Dict[SlotKind, bool] = {
            slot.kind: bool(slot.required) for slot in rc.schema.slots
        }
        order = 0
        for slot_index, slot in enumerate(rc.filled):
            for item_index, item in enumerate(slot.items):
                key = f"{slot_index}:{item_index}"
                sections.append(BudgetSection(
                    key=key,
                    text=item.text,
                    kind=slot.kind.value,
                    priority=_slot_priority(slot.kind),
                    required=slot_required.get(slot.kind, False),
                    order=order,
                ))
                order += 1

        result = self.budget_manager.fit(sections, budget_tokens=self.global_limit)
        kept = {section.key: section.text for section in result.sections}
        for slot_index, slot in enumerate(rc.filled):
            bounded: List[ContextItem] = []
            for item_index, item in enumerate(slot.items):
                key = f"{slot_index}:{item_index}"
                if key not in kept or not kept[key].strip():
                    continue
                bounded.append(ContextItem(
                    text=kept[key],
                    score=item.score,
                    source=item.source,
                    meta=dict(item.meta),
                ))
            slot.items = bounded
            if not slot.items:
                slot.skipped = not slot_required.get(slot.kind, False)
                slot.reason = "global token budget exceeded"

        rc.budget_diagnostics = {
            "global": result.diagnostics(),
            "slots": {
                slot.kind.value: dict(slot.budget)
                for slot in rc.filled
                if slot.budget
            },
        }
        rc.trace.append(
            "context_budget "
            f"before={result.tokens_before} after={result.tokens_after} "
            f"limit={result.budget_tokens}"
        )


@dataclass
class StepObservation:
    step_id: int
    tool_name: str
    result: str = ""
    error: str = ""
    success: bool = True
    created_at: float = field(default_factory=time.time)


class TaskMemBuffer:
    def __init__(self, max_items: int = 20):
        self.max_items = max(1, max_items)
        self._items: List[StepObservation] = []
        self._lock = threading.RLock()

    def push(self, obs: StepObservation):
        with self._lock:
            self._items.append(obs)
            if len(self._items) > self.max_items:
                self._items = self._items[-self.max_items :]

    def reset(self):
        with self._lock:
            self._items = []

    def snapshot(self) -> List[StepObservation]:
        with self._lock:
            return list(self._items)


@dataclass
class ToolCallTrace:
    tool_name: str
    success: bool
    summary: str
    created_at: float = field(default_factory=time.time)


class ToolStateTracker:
    def __init__(self, max_items: int = 10):
        self.max_items = max(1, max_items)
        self._items: List[ToolCallTrace] = []
        self._lock = threading.RLock()

    def record(self, trace: ToolCallTrace):
        if len(trace.summary) > 120:
            trace.summary = trace.summary[:120] + "..."
        with self._lock:
            self._items.append(trace)
            if len(self._items) > self.max_items:
                self._items = self._items[-self.max_items :]

    def snapshot(self) -> List[ToolCallTrace]:
        with self._lock:
            return list(self._items)


@dataclass
class PlannerSnapshot:
    task_id: str
    query: str
    status: str
    phase: str
    total_steps: int = 0
    current_step: int = 0
    interrupted_at: int = 0
    next_step_name: str = ""
    next_step_tool: str = ""


class ProfileSource:
    def __init__(self, preference_provider: Callable[[str], Dict[str, str]], long_term: Optional[Any] = None):
        self.preference_provider = preference_provider
        self.long_term = long_term

    def source_id(self) -> str:
        return "profile"

    def supports(self, kind: SlotKind) -> bool:
        return kind == SlotKind.PROFILE

    def fetch(self, slot: Slot, query: ContextQuery) -> List[ContextItem]:
        items: List[ContextItem] = []
        prefs = self.preference_provider(query.user_id) if self.preference_provider else {}
        for key in sorted(prefs):
            items.append(ContextItem(text=f"{key}: {prefs[key]}", score=1.0, source=self.source_id()))
        return items


class RecallSource:
    def __init__(
        self,
        recall_fn: Callable[[str, int], Iterable[Any]],
        recall_filter_fn: Optional[Callable[..., Iterable[Any]]] = None,
    ):
        self.recall_fn = recall_fn
        self.recall_filter_fn = recall_filter_fn

    def source_id(self) -> str:
        return "recall"

    def supports(self, kind: SlotKind) -> bool:
        return kind == SlotKind.RECALL

    def fetch(self, slot: Slot, query: ContextQuery) -> List[ContextItem]:
        top_k = slot.filter.top_k or 3
        if self.recall_filter_fn:
            recalled = self.recall_filter_fn(
                query.text,
                top_k=top_k,
                categories=slot.filter.categories,
                require_tags=slot.filter.require_tags,
                min_score=slot.filter.min_score,
                max_age_hours=slot.filter.max_age_hours,
            )
        else:
            recalled = self.recall_fn(query.text, top_k) if self.recall_fn else []
        items: List[ContextItem] = []
        for item in recalled:
            text = getattr(item, "content", str(item))
            score = float(getattr(item, "importance", 0.5))
            meta = {
                "category": str(getattr(item, "category", "") or ""),
                "slot_hint": str(getattr(item, "slot_hint", "") or ""),
            }
            tags = getattr(item, "tags", []) or []
            if tags:
                meta["tags"] = ",".join(str(tag) for tag in tags)
            items.append(ContextItem(text=text, score=score, source=self.source_id(), meta=meta))
        return items


class PlannerSource:
    def __init__(self, planner_provider: Callable[[], Optional[PlannerSnapshot]]):
        self.planner_provider = planner_provider

    def source_id(self) -> str:
        return "planner"

    def supports(self, kind: SlotKind) -> bool:
        return kind == SlotKind.PLANNER

    def fetch(self, slot: Slot, query: ContextQuery) -> List[ContextItem]:
        snap = self.planner_provider() if self.planner_provider else None
        if not snap:
            return []
        items = [
            ContextItem(
                text=f"任务 {snap.task_id} 状态={snap.status} 阶段={snap.phase}",
                source=self.source_id(),
            )
        ]
        if snap.total_steps:
            items.append(
                ContextItem(text=f"进度：第 {snap.current_step + 1}/{snap.total_steps} 步", source=self.source_id())
            )
        if snap.next_step_name:
            items.append(
                ContextItem(
                    text=f"下一步：{snap.next_step_name}（工具={snap.next_step_tool or 'none'}）",
                    source=self.source_id(),
                )
            )
        return items


class TaskMemSource:
    def __init__(self, buffer: TaskMemBuffer):
        self.buffer = buffer

    def source_id(self) -> str:
        return "task_memory"

    def supports(self, kind: SlotKind) -> bool:
        return kind == SlotKind.TASK_MEMORY

    def fetch(self, slot: Slot, query: ContextQuery) -> List[ContextItem]:
        items = self.buffer.snapshot() if self.buffer else []
        if slot.filter.top_k > 0:
            items = items[-slot.filter.top_k :]
        result: List[ContextItem] = []
        for obs in items:
            if obs.success:
                summary = obs.result[:200]
                text = f"步骤{obs.step_id} [{obs.tool_name}] -> {summary}"
            else:
                text = f"步骤{obs.step_id} [{obs.tool_name}] 失败: {obs.error}"
            result.append(ContextItem(text=text, source=self.source_id(), meta={"tool": obs.tool_name}))
        return result


class ToolStateSource:
    def __init__(self, tool_provider: Callable[[], Dict[str, Any]], tracker: ToolStateTracker):
        self.tool_provider = tool_provider
        self.tracker = tracker

    def source_id(self) -> str:
        return "tool_state"

    def supports(self, kind: SlotKind) -> bool:
        return kind == SlotKind.TOOL_STATE

    def fetch(self, slot: Slot, query: ContextQuery) -> List[ContextItem]:
        items: List[ContextItem] = []
        tool_map = self.tool_provider() if self.tool_provider else {}
        for name in sorted(tool_map):
            tool = tool_map[name]
            params = ", ".join(p.get("name", "") for p in getattr(tool, "params", []) if p.get("name"))
            hint = f"（参数 {params}）" if params else ""
            items.append(ContextItem(text=f"{name} - {tool.description}{hint}", source=self.source_id()))
        traces = self.tracker.snapshot() if self.tracker else []
        if slot.filter.top_k > 0:
            traces = traces[-slot.filter.top_k :]
        for trace in traces:
            status = "成功" if trace.success else "失败"
            items.append(
                ContextItem(
                    text=f"近期调用 {trace.tool_name} [{status}]: {trace.summary}",
                    source=self.source_id(),
                    meta={"tool": trace.tool_name, "status": status},
                )
            )
        return items


class ConstraintsSource:
    def __init__(self, constraints: Optional[List[str]] = None, policies: Optional[List[Dict[str, str]]] = None):
        self.constraints = constraints
        self.policies = list(policies or policy_snapshot())

    def source_id(self) -> str:
        return "constraints"

    def supports(self, kind: SlotKind) -> bool:
        return kind == SlotKind.CONSTRAINTS

    def fetch(self, slot: Slot, query: ContextQuery) -> List[ContextItem]:
        if self.constraints is not None:
            return [ContextItem(text=text, score=1.0, source=self.source_id()) for text in self.constraints]
        blocks = [policy for policy in self.policies if policy.get("level") == "block"]
        warns = [policy for policy in self.policies if policy.get("level") == "warn"]
        ordered = blocks + warns
        top_k = slot.filter.top_k or len(ordered)
        items: List[ContextItem] = []
        for policy in ordered[:top_k]:
            level = "禁止" if policy.get("level") == "block" else "告警"
            score = 1.0 if policy.get("level") == "block" else 0.5
            items.append(
                ContextItem(
                    text=f"[{level}] {policy.get('reason', '')}",
                    score=score,
                    source=self.source_id(),
                    meta={"level": policy.get("level", ""), "pattern": policy.get("pattern", "")},
                )
            )
        return items


def build_default_assembler(
    *,
    preference_provider: Callable[[str], Dict[str, str]],
    recall_fn: Callable[[str, int], Iterable[Any]],
    tool_provider: Callable[[], Dict[str, Any]],
    planner_provider: Callable[[], Optional[PlannerSnapshot]],
    task_mem: TaskMemBuffer,
    tool_tracker: ToolStateTracker,
    recall_filter_fn: Optional[Callable[..., Iterable[Any]]] = None,
) -> ContextAssembler:
    registry = SourceRegistry()
    registry.register(ConstraintsSource())
    registry.register(ProfileSource(preference_provider))
    registry.register(RecallSource(recall_fn, recall_filter_fn=recall_filter_fn))
    registry.register(PlannerSource(planner_provider))
    registry.register(TaskMemSource(task_mem))
    registry.register(ToolStateSource(tool_provider, tool_tracker))
    return ContextAssembler(default_schemas(), registry)


def default_schemas() -> Dict[str, RuntimeContextSchema]:
    return {
        "chat": RuntimeContextSchema(
            mode="chat",
            slots=[
                Slot(SlotKind.CONSTRAINTS, required=True, filter=SlotFilter(top_k=5, token_budget=220)),
                Slot(SlotKind.PROFILE, filter=SlotFilter(categories=["identity", "preference"], top_k=10, token_budget=300)),
                Slot(
                    SlotKind.RECALL,
                    filter=SlotFilter(categories=["episodic", "fact", "general"], top_k=3, min_score=0.4, token_budget=400),
                ),
            ],
        ),
        "tool": RuntimeContextSchema(
            mode="tool",
            slots=[
                Slot(SlotKind.CONSTRAINTS, required=True, filter=SlotFilter(top_k=8, token_budget=320)),
                Slot(SlotKind.PROFILE, filter=SlotFilter(categories=["identity", "preference"], top_k=8, token_budget=250)),
                Slot(SlotKind.TOOL_STATE, required=True, filter=SlotFilter(top_k=6, token_budget=350)),
                Slot(
                    SlotKind.RECALL,
                    filter=SlotFilter(categories=["episodic", "fact", "general"], top_k=2, min_score=0.5, token_budget=250),
                ),
            ],
        ),
        "react": RuntimeContextSchema(
            mode="react",
            slots=[
                Slot(SlotKind.CONSTRAINTS, required=True, filter=SlotFilter(top_k=10, token_budget=380)),
                Slot(SlotKind.PLANNER, required=True, filter=SlotFilter(token_budget=300)),
                Slot(SlotKind.TASK_MEMORY, filter=SlotFilter(top_k=8, max_age_hours=24, token_budget=350)),
                Slot(SlotKind.TOOL_STATE, required=True, filter=SlotFilter(top_k=8, token_budget=350)),
                Slot(SlotKind.PROFILE, filter=SlotFilter(categories=["identity", "preference"], top_k=6, token_budget=250)),
                Slot(
                    SlotKind.RECALL,
                    filter=SlotFilter(categories=["episodic", "fact", "general", "tool_failure"], top_k=2, min_score=0.5, token_budget=200),
                ),
            ],
        ),
        "rag": RuntimeContextSchema(
            mode="rag",
            slots=[
                Slot(SlotKind.CONSTRAINTS, required=True, filter=SlotFilter(top_k=5, token_budget=220)),
                Slot(SlotKind.PROFILE, filter=SlotFilter(categories=["identity", "preference"], top_k=8, token_budget=300)),
                Slot(
                    SlotKind.RECALL,
                    filter=SlotFilter(categories=["episodic", "fact", "general"], top_k=3, min_score=0.4, token_budget=400),
                ),
            ],
        ),
    }


def _render_slot(slot: FilledSlot) -> str:
    title = _slot_title(slot.kind)
    lines = [f"- {item.text}" for item in slot.items if item.text.strip()]
    if not lines:
        return ""
    return f"【{title}】\n" + "\n".join(lines)


def _slot_title(kind: SlotKind) -> str:
    return {
        SlotKind.PROFILE: "用户画像",
        SlotKind.PLANNER: "任务规划",
        SlotKind.TASK_MEMORY: "任务记忆",
        SlotKind.TOOL_STATE: "可用工具",
        SlotKind.CONSTRAINTS: "硬性约束",
        SlotKind.RECALL: "相关回忆",
    }.get(kind, str(kind))


def _slot_priority(kind: SlotKind) -> int:
    return {
        SlotKind.CONSTRAINTS: 0,
        SlotKind.PLANNER: 1,
        SlotKind.TASK_MEMORY: 2,
        SlotKind.TOOL_STATE: 3,
        SlotKind.PROFILE: 4,
        SlotKind.RECALL: 5,
    }.get(kind, 99)
