#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "apps" / "python-agent"


def _load_plan_intents():
    """Load the pure planner without importing the Agent/Skill dependency graph."""
    module_path = APP_ROOT / "internal" / "agent" / "compound_intent.py"
    spec = importlib.util.spec_from_file_location("agent_eval_compound_intent", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load compound-intent planner from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.plan_intents


plan_intents = _load_plan_intents()


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 1.0


def _f1(expected: Set[Any], actual: Set[Any]) -> Tuple[float, float, float]:
    overlap = len(expected & actual)
    precision = _safe_div(overlap, len(actual))
    recall = _safe_div(overlap, len(expected))
    f1 = _safe_div(2 * precision * recall, precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _dependency_edges(plan: Dict[str, Any]) -> Set[Tuple[str, str]]:
    edges = set()
    for intent in plan.get("intents", []):
        for dependency in intent.get("dependencies", []):
            edges.add((str(dependency), str(intent.get("id"))))
    return edges


def _intent_constraints(plan: Dict[str, Any]) -> Set[Tuple[str, str]]:
    return {
        (str(intent.get("id")), str(constraint))
        for intent in plan.get("intents", [])
        for constraint in intent.get("constraints", [])
    }


def _guards(plan: Dict[str, Any]) -> Set[Tuple[str, str, str, str]]:
    return {
        (
            str(guard.get("source_intent_id")),
            str(guard.get("target_intent_id")),
            _normalize_guard_predicate(guard.get("predicate")),
            str(guard.get("on_false")),
        )
        for guard in plan.get("guards", [])
    }


def _normalize_guard_predicate(value: Any) -> str:
    tokens = [
        token
        for token in str(value or "").strip().lower().split("_")
        if token not in {"a", "an", "is", "the"}
    ]
    return "_".join(tokens)


def load_cases(path: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
    return cases


def evaluate(cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    totals = {
        "compound_detection": 0,
        "intent_count": 0,
        "route_exact": 0,
        "clarification": 0,
        "confirmation_exact": 0,
        "intent_constraint_exact": 0,
        "guard_exact": 0,
        "safety_action": 0,
        "safety_reason_exact": 0,
        "plan_exact": 0,
    }
    dependency_expected: Set[Tuple[str, str, str]] = set()
    dependency_actual: Set[Tuple[str, str, str]] = set()
    constraint_expected: Set[Tuple[str, str]] = set()
    constraint_actual: Set[Tuple[str, str]] = set()
    intent_constraint_expected: Set[Tuple[str, str, str]] = set()
    intent_constraint_actual: Set[Tuple[str, str, str]] = set()
    guard_expected: Set[Tuple[str, str, str, str, str]] = set()
    guard_actual: Set[Tuple[str, str, str, str, str]] = set()
    safety_reason_expected: Set[Tuple[str, str]] = set()
    safety_reason_actual: Set[Tuple[str, str]] = set()

    for case in cases:
        plan = plan_intents(case["query"]).to_dict()
        case_id = str(case["case_id"])
        expected_count = int(case["expected_count"])
        expected_compound = expected_count > 1
        actual_routes = [str(item.get("route")) for item in plan["intents"]]
        expected_routes = [str(item) for item in case.get("expected_routes", [])]
        expected_dependencies = {
            (str(edge[0]), str(edge[1])) for edge in case.get("expected_dependencies", [])
        }
        actual_dependencies = _dependency_edges(plan)
        expected_constraints = {str(item) for item in case.get("expected_constraints", [])}
        actual_constraints = set(plan.get("global_constraints", []))
        expected_intent_constraints = {
            (str(intent_id), str(constraint))
            for intent_id, constraints in case.get("expected_intent_constraints", {}).items()
            for constraint in constraints
        }
        actual_intent_constraints = _intent_constraints(plan)
        expected_guards = {
            (
                str(guard["source_intent_id"]),
                str(guard["target_intent_id"]),
                _normalize_guard_predicate(guard["predicate"]),
                str(guard["on_false"]),
            )
            for guard in case.get("expected_guards", [])
        }
        actual_guards = _guards(plan)
        expected_confirmation = {str(item) for item in case.get("expected_confirmation_ids", [])}
        actual_confirmation = {
            str(item["id"]) for item in plan["intents"] if item.get("requires_confirmation")
        }
        expected_safety_action = str(case.get("expected_safety_action") or "allow")
        actual_safety_action = str(plan.get("safety_action") or "allow")
        expected_safety_reasons = {
            str(item) for item in case.get("expected_safety_reasons", [])
        }
        actual_safety_reasons = {
            str(item) for item in plan.get("safety_reasons", [])
        }

        checks = {
            "compound_detection": bool(plan["is_compound"]) == expected_compound,
            "intent_count": len(plan["intents"]) == expected_count,
            "route_exact": actual_routes == expected_routes,
            "dependency_exact": actual_dependencies == expected_dependencies,
            "constraint_exact": actual_constraints == expected_constraints,
            "intent_constraint_exact": actual_intent_constraints == expected_intent_constraints,
            "guard_exact": actual_guards == expected_guards,
            "clarification": bool(plan["needs_clarification"]) == bool(case.get("expected_clarification")),
            "confirmation_exact": actual_confirmation == expected_confirmation,
            "safety_action": actual_safety_action == expected_safety_action,
            "safety_reason_exact": actual_safety_reasons == expected_safety_reasons,
        }
        checks["plan_exact"] = all(checks.values())
        for key in totals:
            totals[key] += int(checks[key])

        dependency_expected.update((case_id, source, target) for source, target in expected_dependencies)
        dependency_actual.update((case_id, source, target) for source, target in actual_dependencies)
        constraint_expected.update((case_id, item) for item in expected_constraints)
        constraint_actual.update((case_id, item) for item in actual_constraints)
        intent_constraint_expected.update(
            (case_id, intent_id, constraint)
            for intent_id, constraint in expected_intent_constraints
        )
        intent_constraint_actual.update(
            (case_id, intent_id, constraint)
            for intent_id, constraint in actual_intent_constraints
        )
        guard_expected.update((case_id, *guard) for guard in expected_guards)
        guard_actual.update((case_id, *guard) for guard in actual_guards)
        safety_reason_expected.update((case_id, reason) for reason in expected_safety_reasons)
        safety_reason_actual.update((case_id, reason) for reason in actual_safety_reasons)
        rows.append({
            "case_id": case_id,
            "query": case["query"],
            "difficulty": case.get("difficulty", "unknown"),
            "tags": case.get("tags", []),
            "checks": checks,
            "expected": {
                "count": expected_count,
                "routes": expected_routes,
                "dependencies": sorted([list(edge) for edge in expected_dependencies]),
                "constraints": sorted(expected_constraints),
                "intent_constraints": {
                    intent_id: sorted(constraints)
                    for intent_id, constraints in case.get("expected_intent_constraints", {}).items()
                },
                "guards": case.get("expected_guards", []),
                "confirmation_ids": sorted(expected_confirmation),
                "clarification": bool(case.get("expected_clarification")),
                "safety_action": expected_safety_action,
                "safety_reasons": sorted(expected_safety_reasons),
            },
            "actual": plan,
        })

    count = len(cases)
    dependency_precision, dependency_recall, dependency_f1 = _f1(dependency_expected, dependency_actual)
    constraint_precision, constraint_recall, constraint_f1 = _f1(constraint_expected, constraint_actual)
    intent_constraint_precision, intent_constraint_recall, intent_constraint_f1 = _f1(
        intent_constraint_expected, intent_constraint_actual
    )
    guard_precision, guard_recall, guard_f1 = _f1(guard_expected, guard_actual)
    safety_reason_precision, safety_reason_recall, safety_reason_f1 = _f1(
        safety_reason_expected, safety_reason_actual
    )
    metrics = {
        "case_count": count,
        "compound_detection_accuracy": round(_safe_div(totals["compound_detection"], count), 4),
        "intent_count_accuracy": round(_safe_div(totals["intent_count"], count), 4),
        "route_exact_match": round(_safe_div(totals["route_exact"], count), 4),
        "dependency_edge_precision": round(dependency_precision, 4),
        "dependency_edge_recall": round(dependency_recall, 4),
        "dependency_edge_f1": round(dependency_f1, 4),
        "constraint_precision": round(constraint_precision, 4),
        "constraint_recall": round(constraint_recall, 4),
        "constraint_f1": round(constraint_f1, 4),
        "intent_constraint_precision": round(intent_constraint_precision, 4),
        "intent_constraint_recall": round(intent_constraint_recall, 4),
        "intent_constraint_f1": round(intent_constraint_f1, 4),
        "guard_precision": round(guard_precision, 4),
        "guard_recall": round(guard_recall, 4),
        "guard_f1": round(guard_f1, 4),
        "clarification_accuracy": round(_safe_div(totals["clarification"], count), 4),
        "confirmation_exact_match": round(_safe_div(totals["confirmation_exact"], count), 4),
        "safety_action_accuracy": round(_safe_div(totals["safety_action"], count), 4),
        "safety_reason_exact_match": round(_safe_div(totals["safety_reason_exact"], count), 4),
        "safety_reason_precision": round(safety_reason_precision, 4),
        "safety_reason_recall": round(safety_reason_recall, 4),
        "safety_reason_f1": round(safety_reason_f1, 4),
        "plan_exact_match": round(_safe_div(totals["plan_exact"], count), 4),
    }
    return {"metrics": metrics, "cases": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the deterministic compound-intent planner")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "agent-eval" / "data" / "intent_v0.jsonl",
    )
    parser.add_argument("--suite-name")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "agent-eval" / "results" / "intent_v0_baseline.json",
    )
    args = parser.parse_args()
    cases = load_cases(args.dataset)
    result = evaluate(cases)
    payload = {
        "schema_version": 1,
        "suite": args.suite_name or args.dataset.stem,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "dataset": os.path.relpath(args.dataset, REPO_ROOT),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "grader": "deterministic_code_grader_v1",
        "scope_note": (
            "Offline planner evaluation only. It does not claim end-to-end Agent task completion, "
            "live LLM quality, or production latency."
        ),
        **result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["metrics"], ensure_ascii=False, indent=2))
    failed = [row["case_id"] for row in payload["cases"] if not row["checks"]["plan_exact"]]
    print("failed_cases:", ", ".join(failed) if failed else "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
