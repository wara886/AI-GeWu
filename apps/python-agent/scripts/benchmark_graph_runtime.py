#!/usr/bin/env python3
"""Deterministic serial-vs-TaskGraph runtime benchmark.

This benchmark measures scheduler overhead and same-layer concurrency with
sleep-based I/O stand-ins.  It does not claim real LLM/tool latency gains.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from internal.runtime import (
    DEFAULT_EXECUTOR_VERSION,
    GraphCallResult,
    GraphNode,
    GraphRuntime,
    GraphRuntimeConfig,
    NodeStatus,
    TaskGraph,
    node_input_hash,
    result_receipt,
)


TASK_DURATIONS_MS = (80, 100, 120, 90)


def timed_serial() -> float:
    started = time.perf_counter()
    for duration_ms in TASK_DURATIONS_MS:
        time.sleep(duration_ms / 1000.0)
    return (time.perf_counter() - started) * 1000.0


def timed_graph() -> tuple[float, int, bool]:
    active = 0
    peak = 0
    lock = threading.Lock()

    def execute(node, _upstream, _cancel_event):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(int(node.params["duration_ms"]) / 1000.0)
        with lock:
            active -= 1
        return GraphCallResult(True, payload=node.id)

    graph = TaskGraph([
        GraphNode(f"io_{index}", f"I/O {index}", "fixture", params={"duration_ms": duration})
        for index, duration in enumerate(TASK_DURATIONS_MS, 1)
    ])
    started = time.perf_counter()
    result = GraphRuntime(
        graph,
        execute,
        config=GraphRuntimeConfig(max_parallel=2, step_timeout_ms=1000, max_attempts=1),
    ).execute()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return elapsed_ms, peak, result.completed and len(result.observations) == len(TASK_DURATIONS_MS)


def retry_probe() -> dict:
    calls = 0

    def execute(node, upstream, _cancel_event):
        nonlocal calls
        if node.id == "source":
            calls += 1
            if calls == 1:
                return GraphCallResult(False, error="transient fixture failure", retryable=True)
            return GraphCallResult(True, payload="evidence")
        return GraphCallResult(True, payload=upstream.get("source", "missing"))

    graph = TaskGraph([
        GraphNode("source", "Source", "fixture"),
        GraphNode("answer", "Answer", "fixture", depends_on=["source"]),
    ])
    result = GraphRuntime(
        graph,
        execute,
        config=GraphRuntimeConfig(max_parallel=2, max_attempts=2, retry_delay_ms=0, step_timeout_ms=1000),
    ).execute()
    return {
        "completed": result.completed,
        "source_attempts": calls,
        "retry_count": graph.nodes["source"].retry_count,
        "downstream_received_upstream": graph.nodes["answer"].result == "evidence",
        "node_statuses": {node_id: node.status.value for node_id, node in graph.nodes.items()},
    }


def resume_probe() -> dict:
    graph = TaskGraph([
        GraphNode(
            "write",
            "Side effect",
            "fixture",
            side_effecting=True,
            idempotency_key="write:artifact.docx",
        ),
        GraphNode("review", "Review", "fixture", depends_on=["write"]),
    ])
    graph.nodes["write"].status = NodeStatus.DONE
    graph.nodes["write"].result = "artifact.docx"
    graph.nodes["write"].attempt_count = 1
    graph.nodes["write"].input_hash = node_input_hash(graph.nodes["write"], {}, DEFAULT_EXECUTOR_VERSION)
    graph.nodes["write"].receipt = result_receipt("artifact.docx")
    checkpoint = GraphRuntime(graph, lambda *_: GraphCallResult(True, payload="unused")).checkpoint()
    called = []

    def execute(node, upstream, _cancel_event):
        called.append(node.id)
        return GraphCallResult(True, payload=upstream.get("write", "missing"))

    restored = GraphRuntime.from_checkpoint(checkpoint, execute, config=GraphRuntimeConfig(max_attempts=1))
    result = restored.execute()
    return {
        "completed": result.completed,
        "executed_nodes": called,
        "completed_side_effect_replayed": "write" in called,
        "artifact_preserved": restored.graph.nodes["write"].result == "artifact.docx",
        "checkpoint_version": checkpoint.get("checkpoint_version"),
        "receipt_verified": restored.graph.nodes["write"].receipt.get("kind") == "result_sha256",
    }


def run(repeats: int) -> dict:
    serial_ms = [timed_serial() for _ in range(repeats)]
    graph_runs = [timed_graph() for _ in range(repeats)]
    graph_ms = [item[0] for item in graph_runs]
    serial_median = statistics.median(serial_ms)
    graph_median = statistics.median(graph_ms)
    retry = retry_probe()
    resume = resume_probe()
    result = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "workload": {
            "kind": "deterministic_sleep_io_fixture",
            "durations_ms": list(TASK_DURATIONS_MS),
            "repeats": repeats,
            "graph_max_parallel": 2,
        },
        "serial": {"runs_ms": [round(value, 2) for value in serial_ms], "median_ms": round(serial_median, 2)},
        "task_graph": {
            "runs_ms": [round(value, 2) for value in graph_ms],
            "median_ms": round(graph_median, 2),
            "peak_parallelism": max(item[1] for item in graph_runs),
            "all_runs_completed": all(item[2] for item in graph_runs),
        },
        "speedup": round(serial_median / graph_median, 3) if graph_median else None,
        "retry_probe": retry,
        "resume_probe": resume,
        "scope_note": "Synthetic I/O scheduler benchmark; not a live LLM/API latency benchmark.",
    }
    result["gate_passed"] = bool(
        result["task_graph"]["all_runs_completed"]
        and result["task_graph"]["peak_parallelism"] == 2
        and graph_median < serial_median
        and retry["completed"]
        and retry["source_attempts"] == 2
        and retry["downstream_received_upstream"]
        and resume["completed"]
        and not resume["completed_side_effect_replayed"]
        and resume["artifact_preserved"]
        and resume["receipt_verified"]
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(max(1, args.repeats))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
