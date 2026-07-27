#!/usr/bin/env python3
"""Offline re-score of the frozen Intent tune40 with normalize_constraint_scope applied.

Reads the stored raw-model (parse_method=structured_llm_poc_v1) Policy v2.1 tune result,
applies the deterministic A-class scope normalizer to each already-parsed plan, and
recomputes the constraint checks / F1s with ZERO model calls and no product-path change.

Discipline: reads frozen tune40 output only. It does not read/run validation or final,
does not call the model, and does not modify any product code. Emits an audit JSON with
per-case before/after so no case is allowed to regress silently.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
TUNE_RESULT = (
    SCRIPT_DIR.parent
    / "results"
    / "intent_s4_policy_v2_1_tune_structured_terra_v1_20260726.json"
)
OUTPUT = (
    SCRIPT_DIR.parent
    / "results"
    / "intent_s4_scope_normalizer_tune_rescore_20260726.json"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PLANNER = _load_module("scope_rescore_planner", SCRIPT_DIR / "structured_intent_planner.py")
EVAL = _load_module("scope_rescore_eval", SCRIPT_DIR / "eval_intent_plan.py")


def _global_set(plan: Dict[str, Any]) -> Set[str]:
    return {str(c) for c in plan.get("global_constraints", [])}


def _node_set(plan: Dict[str, Any]) -> Set[Tuple[str, str]]:
    return {
        (str(intent.get("id")), str(constraint))
        for intent in plan.get("intents", [])
        for constraint in intent.get("constraints", [])
    }


def _expected_global(case_expected: Dict[str, Any]) -> Set[str]:
    return {str(c) for c in case_expected.get("constraints", [])}


def _expected_node(case_expected: Dict[str, Any]) -> Set[Tuple[str, str]]:
    return {
        (str(nid), str(c))
        for nid, cons in (case_expected.get("intent_constraints") or {}).items()
        for c in cons
    }


def main() -> int:
    data = json.loads(TUNE_RESULT.read_text(encoding="utf-8"))
    cases = data["cases"]

    # Accumulators for suite-level F1 (same tuple convention as eval_intent_plan.evaluate).
    g_exp: Set[Tuple[str, str]] = set()
    g_before: Set[Tuple[str, str]] = set()
    g_after: Set[Tuple[str, str]] = set()
    n_exp: Set[Tuple[str, str, str]] = set()
    n_before: Set[Tuple[str, str, str]] = set()
    n_after: Set[Tuple[str, str, str]] = set()

    plan_exact_before = 0
    plan_exact_after = 0
    regressions: List[str] = []
    fixed: List[str] = []
    changed: List[Dict[str, Any]] = []

    for case in cases:
        cid = str(case["case_id"])
        expected = case["expected"]
        checks = case["checks"]

        before_plan = case["actual"]
        after_plan = PLANNER.normalize_constraint_scope(
            PLANNER.StructuredPlan(before_plan)
        ).to_dict()

        exp_g = _expected_global(expected)
        exp_n = _expected_node(expected)
        bg, ag = _global_set(before_plan), _global_set(after_plan)
        bn, an = _node_set(before_plan), _node_set(after_plan)

        # Recompute the two constraint checks; every other check is untouched by the
        # normalizer, so reuse the stored booleans for the plan_exact recomputation.
        constraint_exact_before = bg == exp_g
        constraint_exact_after = ag == exp_g
        node_exact_before = bn == exp_n
        node_exact_after = an == exp_n

        other_checks = all(
            v
            for k, v in checks.items()
            if k not in {"plan_exact", "constraint_exact", "intent_constraint_exact"}
        )
        pe_before = other_checks and constraint_exact_before and node_exact_before
        pe_after = other_checks and constraint_exact_after and node_exact_after
        plan_exact_before += int(pe_before)
        plan_exact_after += int(pe_after)

        if pe_before and not pe_after:
            regressions.append(cid)
        if not pe_before and pe_after:
            fixed.append(cid)
        if bg != ag or bn != an:
            changed.append({
                "case_id": cid,
                "query": case["query"],
                "global_before": sorted(bg),
                "global_after": sorted(ag),
                "node_before": sorted([list(t) for t in bn]),
                "node_after": sorted([list(t) for t in an]),
                "plan_exact_before": pe_before,
                "plan_exact_after": pe_after,
            })

        g_exp.update((cid, c) for c in exp_g)
        g_before.update((cid, c) for c in bg)
        g_after.update((cid, c) for c in ag)
        n_exp.update((cid, *t) for t in exp_n)
        n_before.update((cid, *t) for t in bn)
        n_after.update((cid, *t) for t in an)

    def f1(expected: Set[Any], actual: Set[Any]) -> float:
        return round(EVAL._f1(expected, actual)[2], 4)

    count = len(cases)
    summary = {
        "source_result": str(TUNE_RESULT.relative_to(SCRIPT_DIR.parent.parent.parent)),
        "planner_change": "normalize_constraint_scope (A-class scope promotion, benchmark-only)",
        "model_calls": 0,
        "case_count": count,
        "plan_exact_before": round(plan_exact_before / count, 4),
        "plan_exact_after": round(plan_exact_after / count, 4),
        "global_constraint_f1_before": f1(g_exp, g_before),
        "global_constraint_f1_after": f1(g_exp, g_after),
        "node_constraint_f1_before": f1(n_exp, n_before),
        "node_constraint_f1_after": f1(n_exp, n_after),
        "fixed_cases": fixed,
        "regressed_cases": regressions,
        "no_regression": regressions == [],
        "changed_cases": changed,
    }
    OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "changed_cases"}, ensure_ascii=False, indent=2))
    print(f"\nwrote {OUTPUT}")
    return 0 if summary["no_regression"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
