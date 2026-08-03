from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class RuntimeStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    WAITING_FOR_USER = "waiting_for_user"


class RuntimePhase(str, Enum):
    PLANNING = "planning"
    EXECUTING = "executing"
    GENERATING = "generating"
    DONE = "done"
    INTERRUPTED = "interrupted"
    FAILED = "failed"
    CANCELLED = "cancelled"
    WAITING_FOR_USER = "waiting_for_user"


@dataclass
class RuntimeState:
    task_id: str
    query: str
    parent_task_id: str = ""
    mode: str = "chat"
    status: RuntimeStatus = RuntimeStatus.CREATED
    phase: RuntimePhase = RuntimePhase.PLANNING
    current_step: int = 0
    total_steps: int = 0
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    interrupted_at: int = 0
    error: str = ""
    events: List[Dict[str, Any]] = field(default_factory=list)
    graph_state: Optional[Dict[str, Any]] = field(default=None, repr=False)
    graph_checkpoint: Optional[Dict[str, Any]] = field(default=None, repr=False)
    event_sink: Optional[Callable[[int, Dict[str, Any]], None]] = field(default=None, repr=False, compare=False)

    def start(self, mode: Optional[str] = None):
        if mode:
            self.mode = mode
        self.status = RuntimeStatus.RUNNING
        self.phase = RuntimePhase.EXECUTING
        self._touch("start", mode=self.mode)

    def set_phase(self, phase: Any):
        self.phase = RuntimePhase(phase)
        self._touch("phase", phase=self.phase.value)

    def step(self, name: str = "", tool: str = ""):
        self.current_step += 1
        self._touch("step", step=self.current_step, name=name, tool=tool)

    def complete(self):
        self.status = RuntimeStatus.COMPLETED
        self.phase = RuntimePhase.DONE
        self.completed_at = time.time()
        self._touch("complete")

    def wait_for_user(self, reason: str = "clarification"):
        self.status = RuntimeStatus.WAITING_FOR_USER
        self.phase = RuntimePhase.WAITING_FOR_USER
        self.completed_at = None
        self._touch("waiting_for_user", reason=reason)

    def fail(self, error: str):
        self.status = RuntimeStatus.FAILED
        self.phase = RuntimePhase.FAILED
        self.error = error
        self.completed_at = time.time()
        self._touch("fail", error=error)

    def interrupt(self):
        self.status = RuntimeStatus.INTERRUPTED
        self.phase = RuntimePhase.INTERRUPTED
        self.interrupted_at = self.current_step
        self.completed_at = time.time()
        self._touch("interrupt", step=self.current_step)

    def cancel(self):
        if self.status == RuntimeStatus.CANCELLED:
            return
        self.status = RuntimeStatus.CANCELLED
        self.phase = RuntimePhase.CANCELLED
        self.interrupted_at = self.current_step
        self.completed_at = time.time()
        self._touch("cancel", step=self.current_step)

    def record_event(self, event: str, **payload: Any):
        self._touch(event, **payload)

    def set_graph(self, graph: Optional[Dict[str, Any]]):
        self.graph_state = dict(graph or {}) if graph else None
        self.updated_at = time.time()

    def set_graph_checkpoint(self, checkpoint: Optional[Dict[str, Any]]):
        self.graph_checkpoint = dict(checkpoint or {}) if checkpoint else None
        self.updated_at = time.time()

    def snapshot(self) -> Dict[str, Any]:
        end = self.completed_at or self.updated_at or time.time()
        previous = self.started_at
        timeline = []
        for item in self.events:
            event = dict(item)
            ts = float(event.get("ts") or previous)
            event["delta_ms"] = max(0, int((ts - previous) * 1000))
            previous = ts
            timeline.append(event)
        return {
            "task_id": self.task_id,
            "query": self.query,
            "parent_task_id": self.parent_task_id,
            "mode": self.mode,
            "status": self.status.value,
            "phase": self.phase.value,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "interrupted_at": self.interrupted_at,
            "error": self.error,
            "events": timeline,
            "total_duration_ms": max(0, int((end - self.started_at) * 1000)),
            "graph": self.graph(),
            "graph_checkpoint": dict(self.graph_checkpoint or {}),
        }

    def graph(self) -> Dict[str, Any]:
        if self.graph_state:
            raw_nodes = [dict(item) for item in self.graph_state.get("nodes") or []]
            raw_edges = [dict(item) for item in self.graph_state.get("edges") or []]
            ids = {str(item.get("id") or "") for item in raw_nodes}
            nodes = [{
                "id": "start",
                "label": "开始",
                "type": "start",
                "status": "completed" if self.status != RuntimeStatus.CREATED else "pending",
            }]
            nodes.extend({
                **item,
                "label": item.get("label") or item.get("name") or item.get("executor") or item.get("id"),
                "type": item.get("type") or "node",
                "tool": item.get("tool") or item.get("executor") or "",
            } for item in raw_nodes)
            roots = sorted(ids - {str(edge.get("to") or "") for edge in raw_edges})
            leaves = sorted(ids - {str(edge.get("from") or "") for edge in raw_edges})
            edges = [{"from": "start", "to": node_id} for node_id in roots]
            edges.extend(raw_edges)
            nodes.append({"id": "end", "label": self.phase.value, "type": "end", "status": self.status.value})
            edges.extend({"from": node_id, "to": "end"} for node_id in leaves)
            return {"nodes": nodes, "edges": edges}
        nodes = [
            {
                "id": "start",
                "label": "开始",
                "type": "start",
                "status": "completed" if self.status != RuntimeStatus.CREATED else "pending",
            }
        ]
        edges = []
        previous = "start"
        step_index = 0
        for event in self.events:
            if event.get("event") != "step":
                continue
            step_index += 1
            node_id = f"step_{step_index}"
            nodes.append(
                {
                    "id": node_id,
                    "label": event.get("name") or f"步骤 {step_index}",
                    "type": "tool" if event.get("tool") else "step",
                    "status": "completed",
                    "tool": event.get("tool", ""),
                }
            )
            edges.append({"from": previous, "to": node_id})
            previous = node_id
        end_status = self.status.value
        nodes.append({"id": "end", "label": self.phase.value, "type": "end", "status": end_status})
        edges.append({"from": previous, "to": "end"})
        return {"nodes": nodes, "edges": edges}

    def _touch(self, event: str, **payload: Any):
        self.updated_at = time.time()
        item = {"event": event, "ts": self.updated_at, **payload}
        self.events.append(item)
        if self.event_sink is not None:
            try:
                self.event_sink(len(self.events), dict(item))
            except Exception:
                pass
