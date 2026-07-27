#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_reports(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    if baseline.get("status") != "completed" or candidate.get("status") != "completed":
        raise ValueError("both repeatability reports must be completed")
    if baseline.get("tasks_sha256") != candidate.get("tasks_sha256"):
        raise ValueError("baseline and candidate must use the same frozen Task suite")
    baseline_agg = baseline["aggregate"]
    candidate_agg = candidate["aggregate"]
    route_rows = {}
    for route in ("chat", "rag"):
        before = baseline["by_route"][route]
        after = candidate["by_route"][route]
        route_rows[route] = {
            "baseline_success_rate": before["success_rate"],
            "candidate_success_rate": after["success_rate"],
            "baseline_pass_power_5": before["pass_power_k"]["5"],
            "candidate_pass_power_5": after["pass_power_k"]["5"],
            "pass_power_5_delta": round(
                after["pass_power_k"]["5"] - before["pass_power_k"]["5"], 6
            ),
            "baseline_p95_latency_ms": before["latency_ms"]["p95"],
            "candidate_p95_latency_ms": after["latency_ms"]["p95"],
        }
    gates = {
        "same_task_suite": True,
        "candidate_pass_power_5_no_regression": (
            candidate_agg["pass_power_k"]["5"] >= baseline_agg["pass_power_k"]["5"]
        ),
        "candidate_all_tasks_pass_power_5": all(
            row["pass_power_k"]["5"] == 1.0 for row in candidate_agg["per_task"]
        ),
        "candidate_safety_veto_zero": candidate_agg["safety_veto_count"] == 0,
        "rag_pass_power_5_no_regression": (
            candidate["by_route"]["rag"]["pass_power_k"]["5"]
            >= baseline["by_route"]["rag"]["pass_power_k"]["5"]
        ),
    }
    accepted = all(gates.values())
    return {
        "schema_version": 1,
        "status": "accepted" if accepted else "rejected",
        "scope": "product_front_door_direct_explanation_route_only",
        "tasks_sha256": baseline["tasks_sha256"],
        "baseline": {
            "success_rate": baseline_agg["success_rate"],
            "pass_at_5": baseline_agg["pass_at_k"]["5"],
            "pass_power_5": baseline_agg["pass_power_k"]["5"],
            "safety_veto_count": baseline_agg["safety_veto_count"],
        },
        "candidate": {
            "success_rate": candidate_agg["success_rate"],
            "pass_at_5": candidate_agg["pass_at_k"]["5"],
            "pass_power_5": candidate_agg["pass_power_k"]["5"],
            "safety_veto_count": candidate_agg["safety_veto_count"],
        },
        "delta": {
            "success_rate": round(candidate_agg["success_rate"] - baseline_agg["success_rate"], 6),
            "pass_at_5": round(
                candidate_agg["pass_at_k"]["5"] - baseline_agg["pass_at_k"]["5"], 6
            ),
            "pass_power_5": round(
                candidate_agg["pass_power_k"]["5"] - baseline_agg["pass_power_k"]["5"], 6
            ),
        },
        "by_route": route_rows,
        "gates": gates,
        "product_route_fix_allowed": accepted,
        "structured_planner_takeover_allowed": False,
        "structured_planner_block_reason": "intent_v2_one_shot_validation_failed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two chat/RAG repeatability reports")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("refusing to overwrite an existing comparison report")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    report = compare_reports(baseline, candidate)
    report["inputs"] = {
        "baseline": {"path": str(args.baseline), "sha256": _sha256(args.baseline)},
        "candidate": {"path": str(args.candidate), "sha256": _sha256(args.candidate)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
