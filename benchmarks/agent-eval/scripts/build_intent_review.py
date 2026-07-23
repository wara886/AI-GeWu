#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


LABEL_FIELDS = (
    "expected_count",
    "expected_routes",
    "expected_dependencies",
    "expected_constraints",
    "expected_intent_constraints",
    "expected_confirmation_ids",
    "expected_clarification",
)


def _load_validator(script: Path):
    spec = importlib.util.spec_from_file_location("intent_review_validator", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load validator from {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def build_review(candidate_path: Path, decisions_path: Path, validator_script: Path) -> List[Dict[str, Any]]:
    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    candidate_hash = _sha256(candidate_path)
    if candidate_hash != decisions["candidate_sha256"]:
        raise ValueError(f"candidate hash mismatch: {candidate_hash}")
    candidates = _read_jsonl(candidate_path)
    validator = _load_validator(validator_script)
    constraint_overrides = decisions.get("constraint_overrides", {})
    local_constraint_overrides = decisions.get("local_constraint_overrides", {})
    structure_overrides = decisions.get("structure_overrides", {})
    abstentions = decisions.get("abstentions", {})
    known_ids = {row["case_id"] for row in candidates}
    referenced_ids = (
        set(constraint_overrides)
        | set(local_constraint_overrides)
        | set(structure_overrides)
        | set(abstentions)
    )
    unknown = sorted(referenced_ids - known_ids)
    if unknown:
        raise ValueError(f"decision file references unknown cases: {', '.join(unknown)}")

    reviewed_at = decisions.get("reviewed_at") or datetime.now(timezone.utc).isoformat()
    rows: List[Dict[str, Any]] = []
    for candidate in candidates:
        case_id = candidate["case_id"]
        normalized = dict(candidate)
        normalized.setdefault("expected_intent_constraints", {})
        issues = []
        changed = False
        if case_id in constraint_overrides:
            normalized["expected_constraints"] = constraint_overrides[case_id]
            changed = True
            issues.append({
                "field": "expected_constraints",
                "code": "explicit_constraint_only",
                "rationale": (
                    "The candidate inferred one or more global constraints from the selected route or desired quality; "
                    "only constraints explicitly stated by the user are retained."
                ),
            })
        if case_id in local_constraint_overrides:
            normalized["expected_intent_constraints"] = local_constraint_overrides[case_id]
            changed = True
            issues.append({
                "field": "expected_intent_constraints",
                "code": "node_scoped_constraint",
                "rationale": "The instruction applies to one atomic node and must not constrain the entire plan.",
            })
        if case_id in structure_overrides:
            override = structure_overrides[case_id]
            rationale = override.get("rationale", "Atomic task structure or dependency direction required correction.")
            for field, value in override.items():
                if field != "rationale":
                    normalized[field] = value
            changed = True
            issues.append({
                "field": "plan_structure",
                "code": "atomic_structure_revision",
                "rationale": rationale,
            })

        decision = "revise" if changed else "accept"
        confidence = 0.92 if changed else 0.95
        if case_id in abstentions:
            decision = "abstain"
            confidence = 0.5
            issues.append({
                "field": abstentions[case_id]["field"],
                "code": abstentions[case_id]["code"],
                "rationale": abstentions[case_id]["rationale"],
            })

        case_errors = validator.validate_case(normalized, "candidate")
        if case_errors:
            raise ValueError(f"reviewed labels invalid for {case_id}: {'; '.join(case_errors)}")
        labels = {field: normalized[field] for field in LABEL_FIELDS}
        rows.append({
            "review_schema_version": 1,
            "case_id": case_id,
            "candidate_sha256": candidate_hash,
            "reviewer": decisions["reviewer"],
            "reviewed_at": reviewed_at,
            "decision": decision,
            "confidence": confidence,
            "issues": issues,
            "reviewed_labels": labels,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Build an immutable full-lane intent review")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--validator",
        type=Path,
        default=Path(__file__).with_name("validate_intent_suite.py"),
    )
    args = parser.parse_args()
    rows = build_review(args.candidate, args.decisions, args.validator)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    decision_counts = Counter(row["decision"] for row in rows)
    issue_counts = Counter(issue["code"] for row in rows for issue in row["issues"])
    report = {
        "schema_version": 1,
        "status": "ok",
        "candidate": str(args.candidate),
        "candidate_sha256": _sha256(args.candidate),
        "review": str(args.output),
        "review_sha256": _sha256(args.output),
        "case_count": len(rows),
        "decision_counts": dict(sorted(decision_counts.items())),
        "issue_counts": dict(sorted(issue_counts.items())),
        "reviewer": rows[0]["reviewer"] if rows else {},
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
