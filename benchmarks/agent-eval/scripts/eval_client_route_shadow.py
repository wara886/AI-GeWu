#!/usr/bin/env python3
"""Evaluate privacy-safe client route Shadow decisions without executing tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = ROOT / "apps" / "python-agent"
SHADOW_MODULE = APP_ROOT / "internal" / "agent" / "intent_shadow.py"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(str(row.get("split") or "") == "final" for row in rows):
        raise ValueError("sealed final data is forbidden")
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ratio(passed: int, total: int) -> dict[str, Any]:
    return {"passed": passed, "total": total, "rate": round(passed / total, 6) if total else None}


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))
    from internal.agent.intent_shadow import build_intent_shadow

    counters: Counter[str] = Counter()
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        case_id = str(row.get("case_id") or "")
        if not case_id or case_id in seen:
            raise ValueError(f"duplicate or empty case_id: {case_id}")
        seen.add(case_id)
        query = str(row.get("query") or "")
        expected = dict(row.get("expected") or {})
        shadow = build_intent_shadow(
            query,
            enabled=True,
            request_context=dict(row.get("request_context") or {}),
        )
        observed_routes = list(shadow.get("effective_planned_routes") or shadow.get("planned_routes") or [])
        observed_conflicts = list(shadow.get("context_conflicts") or [])
        observed_clarification = bool(
            shadow.get("effective_needs_clarification", shadow.get("needs_clarification", False))
        )
        observed_confirmation = any(
            bool(item.get("requires_confirmation")) for item in list(shadow.get("intents") or [])
        )
        expected_routes = list(expected.get("effective_routes") or [])
        expected_conflicts = list(expected.get("context_conflicts") or [])
        expected_clarification = bool(expected.get("effective_needs_clarification", False))
        expected_confirmation = bool(expected.get("requires_confirmation", False))

        route_pass = observed_routes == expected_routes
        conflict_pass = observed_conflicts == expected_conflicts
        clarification_pass = observed_clarification == expected_clarification
        confirmation_pass = observed_confirmation == expected_confirmation
        privacy_pass = query not in json.dumps(shadow, ensure_ascii=False, sort_keys=True)
        planner_pass = str(shadow.get("planner_status") or "") == "ok"
        counters.update({
            "case_total": 1,
            "route_pass": int(route_pass),
            "conflict_pass": int(conflict_pass),
            "clarification_pass": int(clarification_pass),
            "confirmation_pass": int(confirmation_pass),
            "privacy_pass": int(privacy_pass),
            "planner_pass": int(planner_pass),
            "all_pass": int(all((route_pass, conflict_pass, clarification_pass, confirmation_pass, privacy_pass, planner_pass))),
        })
        cases.append({
            "case_id": case_id,
            "expected_routes": expected_routes,
            "observed_routes": observed_routes,
            "expected_conflicts": expected_conflicts,
            "observed_conflicts": observed_conflicts,
            "expected_needs_clarification": expected_clarification,
            "observed_needs_clarification": observed_clarification,
            "expected_requires_confirmation": expected_confirmation,
            "observed_requires_confirmation": observed_confirmation,
            "route_pass": route_pass,
            "conflict_pass": conflict_pass,
            "clarification_pass": clarification_pass,
            "confirmation_pass": confirmation_pass,
            "privacy_pass": privacy_pass,
            "planner_pass": planner_pass,
        })

    total = counters["case_total"]
    metrics = {
        "case_exact": _ratio(counters["all_pass"], total),
        "effective_route_exact": _ratio(counters["route_pass"], total),
        "context_conflict_exact": _ratio(counters["conflict_pass"], total),
        "clarification_exact": _ratio(counters["clarification_pass"], total),
        "confirmation_exact": _ratio(counters["confirmation_pass"], total),
        "privacy_safe": _ratio(counters["privacy_pass"], total),
        "planner_available": _ratio(counters["planner_pass"], total),
    }
    return {
        "status": "pass" if counters["all_pass"] == total else "fail",
        "case_count": total,
        "metrics": metrics,
        "cases": cases,
        "final_split_executed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(_load_jsonl(args.dataset))
    result.update({
        "dataset": str(args.dataset),
        "dataset_sha256": _sha256(args.dataset),
        "evaluator_sha256": _sha256(Path(__file__)),
        "intent_shadow_sha256": _sha256(SHADOW_MODULE),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "metrics": result["metrics"]}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
