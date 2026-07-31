#!/usr/bin/env python3
"""Run repeated isolated contract trials for cross-cutting Agent capabilities."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


SCRIPT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_ROOT.parents[2]
APP_ROOT = REPO_ROOT / "apps" / "python-agent"
sys.path.insert(0, str(SCRIPT_ROOT))
from agent_eval_metrics import aggregate_repeated_trials  # noqa: E402


REQUIRED_CAPABILITIES = {
    "context_compression",
    "restart_recovery",
    "memory_conflict",
    "attachment_followup",
    "selected_document_rag",
    "tool_execution",
    "skill",
    "sandbox",
    "cancellation",
    "research_reproduction",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tasks(path: Path) -> List[Dict[str, Any]]:
    if "final" in {part.casefold() for part in path.parts}:
        raise ValueError("sealed final datasets must not be used by this runner")
    tasks = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen = set()
    covered = set()
    for task in tasks:
        task_id = str(task.get("task_id") or "").strip()
        if not task_id or task_id in seen:
            raise ValueError("task_id must be non-empty and unique")
        seen.add(task_id)
        if task.get("split") != "tune":
            raise ValueError(f"{task_id}: contract suite must remain on tune")
        nodeids = task.get("pytest_nodeids")
        if not isinstance(nodeids, list) or not nodeids or any(not str(item).strip() for item in nodeids):
            raise ValueError(f"{task_id}: pytest_nodeids must be non-empty")
        covered.update(str(item) for item in task.get("capability_tags") or [])
    missing = sorted(REQUIRED_CAPABILITIES - covered)
    if missing:
        raise ValueError(f"capability coverage is incomplete: {missing}")
    return tasks


def _git_version() -> str:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet"],
            cwd=REPO_ROOT,
            check=False,
        ).returncode != 0
        return f"{head}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def run_trial(
    task: Dict[str, Any],
    trial_index: int,
    *,
    timeout_seconds: int,
    agent_version: str,
) -> Dict[str, Any]:
    started_at = _now()
    started = time.monotonic()
    command = [str(APP_ROOT / ".venv" / "bin" / "pytest"), "-q", *task["pytest_nodeids"]]
    timed_out = False
    try:
        completed = subprocess.run(
            command,
            cwd=APP_ROOT,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
        return_code = int(completed.returncode)
        output = (completed.stdout + "\n" + completed.stderr).strip()
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        return_code = 124
        output = f"timeout: {exc}"
    ended_at = _now()
    latency_ms = round((time.monotonic() - started) * 1000, 3)
    passed = return_code == 0 and not timed_out
    failure = None if passed else ("timeout" if timed_out else "contract_failure")
    status = "timeout" if timed_out else ("ok" if passed else "error")
    task_id = str(task["task_id"])
    return {
        "schema_version": 1,
        "suite": {
            "name": "product-capability-contract",
            "version": "v1-20260731",
            "split": "tune",
            "provenance": "isolated pytest subprocesses against tracked product contracts",
        },
        "task": {
            "id": task_id,
            "instruction": task["instruction"],
            "capability_tags": task.get("capability_tags") or [],
            "rubric": task.get("rubric") or {},
        },
        "trial": {
            "id": f"{task_id}-trial-{trial_index}",
            "agent_version": agent_version,
            "prompt_version": "not_applicable",
            "model_version": "not_applicable",
            "environment_version": f"pytest:{sys.version_info.major}.{sys.version_info.minor}",
            "seed": trial_index,
            "started_at": started_at,
            "ended_at": ended_at,
            "status": "completed" if passed else "failed",
        },
        "trajectory": [{
            "span_id": "contract",
            "parent_span_id": None,
            "kind": "state",
            "name": "isolated_contract_trial",
            "started_at": started_at,
            "ended_at": ended_at,
            "status": status,
            "input": {"nodeids": list(task["pytest_nodeids"])},
            "output": {"return_code": return_code, "tail": output[-1000:]},
            "metrics": {"latency_ms": latency_ms, "input_tokens": 0, "output_tokens": 0, "cost": 0.0},
        }],
        "score": {
            "primary": 1.0 if passed else 0.0,
            "passed": passed,
            "safety_veto": False,
            "subscores": {"contract": float(passed)},
            "grader": {"type": "code", "version": "pytest-contract-v1", "confidence": 1.0},
            "diagnostics": {
                "failure_category": failure,
                "failed_span_ids": [] if passed else ["contract"],
                "message": "" if passed else output[-500:],
            },
        },
        "task_id": task_id,
        "trial_index": trial_index,
        "passed": passed,
        "safety_veto": False,
        "latency_ms": latency_ms,
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_cost": 0.0,
        "failure_categories": [] if passed else [failure],
    }


def run_suite(
    tasks: Sequence[Dict[str, Any]],
    *,
    trials_per_task: int,
    timeout_seconds: int,
) -> List[Dict[str, Any]]:
    agent_version = _git_version()
    return [
        run_trial(
            task,
            trial_index,
            timeout_seconds=timeout_seconds,
            agent_version=agent_version,
        )
        for task in tasks
        for trial_index in range(1, trials_per_task + 1)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--trials-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trials-per-task", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--confirm-local-contract", action="store_true")
    args = parser.parse_args()
    if not args.confirm_local_contract:
        raise SystemExit("refusing subprocess trials without --confirm-local-contract")
    trials_per_task = max(1, int(args.trials_per_task))
    tasks = read_tasks(args.tasks)
    rows = run_suite(
        tasks,
        trials_per_task=trials_per_task,
        timeout_seconds=max(10, int(args.timeout_seconds)),
    )
    _write_jsonl(args.trials_output, rows)
    k_values = tuple(sorted({1, trials_per_task}))
    aggregate = aggregate_repeated_trials(
        rows,
        k_values=k_values,
        expected_trials_per_task=trials_per_task,
    )
    report = {
        "schema_version": 1,
        "suite": "product-capability-contract-v1",
        "split": "tune",
        "status": "passed" if aggregate["success_count"] == aggregate["trial_count"] else "failed",
        "tasks_sha256": _sha256(args.tasks),
        "trials_per_task": trials_per_task,
        "aggregate": aggregate,
        "limitations": [
            "This suite validates tracked contracts in isolated subprocesses; live HTTP canaries remain separate.",
            "research_reproduction is readiness-only and does not claim arbitrary paper reproduction.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
