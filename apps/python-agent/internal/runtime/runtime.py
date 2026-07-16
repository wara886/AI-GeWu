from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class RuntimeStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class RuntimePhase(str, Enum):
    PLANNING = "planning"
    EXECUTING = "executing"
    GENERATING = "generating"
    DONE = "done"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


@dataclass
class RuntimeState:
    task_id: str
    query: str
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
        }

    def graph(self) -> Dict[str, Any]:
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
        self.events.append({"event": event, "ts": self.updated_at, **payload})
