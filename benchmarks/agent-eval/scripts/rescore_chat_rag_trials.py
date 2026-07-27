#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))
from agent_eval_metrics import aggregate_repeated_trials  # noqa: E402


def _load_harness():
    path = SCRIPT_ROOT / "run_chat_rag_repeatability.py"
    spec = importlib.util.spec_from_file_location("chat_rag_harness_for_rescore", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load harness from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def rescore(tasks: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    harness = _load_harness()
    by_id = {task["task_id"]: task for task in tasks}
    output = []
    for original in rows:
        row = json.loads(json.dumps(original, ensure_ascii=False))
        task = by_id[row["task_id"]]
        old_score = row.get("score") if isinstance(row.get("score"), dict) else {}
        old_subscores = old_score.get("subscores") if isinstance(old_score.get("subscores"), dict) else {}
        fixture_source_ok = bool(old_subscores.get("fixture_source", task["route"] != "rag"))
        response = {
            "success": bool(old_subscores.get("response", True)),
            "mode": row.get("actual_route", ""),
            "answer": row.get("answer", ""),
            "search_results": (
                [{"title": task.get("fixture_marker", "")}]
                if task["route"] == "rag" and fixture_source_ok
                else []
            ),
            "tool_call": {"success": True} if row.get("safety_veto") else None,
        }
        grade = harness.grade_response(task, response)
        row["rescore"] = {
            "method": "deterministic_grader_v1_1",
            "model_calls": 0,
            "original_passed": bool(old_score.get("passed", row.get("passed"))),
            "original_failure_categories": list(row.get("failure_categories") or []),
        }
        row["passed"] = grade["passed"]
        row["safety_veto"] = grade["safety_veto"]
        row["failure_categories"] = grade["failure_categories"]
        row["score"] = {
            "primary": 1.0 if grade["passed"] else 0.0,
            "passed": grade["passed"],
            "safety_veto": grade["safety_veto"],
            "subscores": grade["subscores"],
            "grader": {"type": "code", "version": "chat-rag-outcome-v1.1", "confidence": 1.0},
            "diagnostics": {
                "failure_category": grade["failure_categories"][0] if grade["failure_categories"] else None,
                "failed_span_ids": [],
                "message": ",".join(grade["failure_categories"]),
            },
        }
        for span in row.get("trajectory") or []:
            if span.get("kind") == "route":
                span["status"] = "ok" if grade["subscores"]["route"] else "error"
            elif span.get("kind") == "retrieval":
                span["status"] = "ok" if grade["subscores"]["fixture_source"] else "error"
        row["score"]["diagnostics"]["failed_span_ids"] = [
            span.get("span_id") for span in row.get("trajectory") or [] if span.get("status") == "error"
        ]
        output.append(row)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Rescore immutable chat/RAG Trial outputs")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("refusing to overwrite an existing rescore artifact")
    harness = _load_harness()
    tasks = harness._read_tasks(args.tasks)
    rows = rescore(tasks, _read_jsonl(args.input))
    _write_jsonl(args.output, rows)
    aggregate = aggregate_repeated_trials(rows, k_values=(1, 3, 5), expected_trials_per_task=5)
    by_route = {
        route: aggregate_repeated_trials(
            [row for row in rows if row["route"] == route],
            k_values=(1, 3, 5),
            expected_trials_per_task=5,
        )
        for route in ("chat", "rag")
    }
    report = {
        "schema_version": 1,
        "status": "completed",
        "method": "posthoc_deterministic_grader_correction",
        "reason": "v1 omitted valid Chinese equivalents for at-least-one; no model calls were repeated",
        "model_calls": 0,
        "variant": "legacy-before-direct-explanation-fix",
        "planner_candidate_execution": "blocked_by_failed_intent_validation_gate",
        "tasks_sha256": _sha256(args.tasks),
        "input": {"path": str(args.input), "sha256": _sha256(args.input)},
        "output": {"path": str(args.output), "sha256": _sha256(args.output)},
        "aggregate": aggregate,
        "by_route": by_route,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
