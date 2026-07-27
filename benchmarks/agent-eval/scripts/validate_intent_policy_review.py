#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


EXPECTED_IDS = {
    "intent-s3a-011", "intent-s3a-021", "intent-s3a-024", "intent-s3a-032",
    "intent-s3a-036", "intent-s3a-044", "intent-s3a-050", "intent-s3a-053",
    "intent-s3a-060", "intent-s3a-065", "intent-s3a-087", "intent-s3a-090",
    "intent-s3a-094", "intent-s3a-103", "intent-s3a-105", "intent-s3a-109",
    "intent-s3a-110", "intent-s3a-115", "intent-s3a-119",
}
LABEL_FIELDS = (
    "expected_count",
    "expected_routes",
    "expected_dependencies",
    "expected_constraints",
    "expected_intent_constraints",
    "expected_guards",
    "expected_confirmation_ids",
    "expected_clarification",
)


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"policy_review_dependency_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_policy_review(
    review_path: Path,
    suite_path: Path,
    validator_script: Path,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    errors: List[str] = []
    try:
        payload = _load_json(review_path)
        suite_rows = _load_jsonl(suite_path)
    except (OSError, json.JSONDecodeError) as exc:
        return ({
            "schema_version": 1,
            "status": "invalid",
            "errors": [f"cannot read input: {exc}"],
        }, [])

    if not isinstance(payload, dict):
        return ({"schema_version": 1, "status": "invalid", "errors": ["review must be an object"]}, [])
    if payload.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    reviewer = payload.get("reviewer")
    if not isinstance(reviewer, dict):
        errors.append("reviewer must be an object")
        reviewer = {}
    for field in ("identity", "model", "independence_note"):
        if not isinstance(reviewer.get(field), str) or not reviewer[field].strip():
            errors.append(f"reviewer.{field} is required")

    suite = {str(row.get("case_id") or ""): row for row in suite_rows}
    if not EXPECTED_IDS.issubset(suite):
        errors.append("suite is missing one or more expected policy-review cases")
    reviews = payload.get("reviews")
    if not isinstance(reviews, list):
        errors.append("reviews must be a list")
        reviews = []
    seen = Counter(str(row.get("case_id") or "") for row in reviews if isinstance(row, dict))
    duplicates = sorted(case_id for case_id, count in seen.items() if case_id and count > 1)
    missing = sorted(EXPECTED_IDS - set(seen))
    extra = sorted(set(seen) - EXPECTED_IDS)
    if duplicates:
        errors.append(f"duplicate cases: {', '.join(duplicates)}")
    if missing:
        errors.append(f"missing cases: {', '.join(missing)}")
    if extra:
        errors.append(f"unexpected cases: {', '.join(extra)}")

    validator = _load_module(validator_script)
    decisions = Counter()
    differences: List[Dict[str, Any]] = []
    for index, row in enumerate(reviews, start=1):
        if not isinstance(row, dict):
            errors.append(f"review {index}: expected an object")
            continue
        case_id = str(row.get("case_id") or "")
        prefix = f"review {index}:{case_id or 'unknown'}"
        decision = row.get("decision")
        if decision not in {"resolve", "abstain"}:
            errors.append(f"{prefix}: decision must be resolve or abstain")
        decisions[str(decision)] += 1
        confidence = row.get("confidence")
        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            errors.append(f"{prefix}: confidence must be between 0 and 1")
        for field in ("rationale", "policy_note"):
            if not isinstance(row.get(field), str):
                errors.append(f"{prefix}: {field} must be a string")
        labels = row.get("reviewed_labels")
        if not isinstance(labels, dict):
            errors.append(f"{prefix}: reviewed_labels must be an object")
            continue
        if set(labels) != set(LABEL_FIELDS):
            errors.append(f"{prefix}: reviewed_labels fields do not match the contract")
            continue
        source = suite.get(case_id, {})
        synthetic_case = {
            "case_id": case_id,
            "query": str(source.get("query") or "policy review placeholder"),
            "difficulty": str(source.get("difficulty") or "hard"),
            "tags": list(source.get("tags") or ["policy_review"]),
            **labels,
        }
        errors.extend(f"{prefix}: {message}" for message in validator.validate_case(synthetic_case, "bare"))
        changed_fields = [
            field
            for field in LABEL_FIELDS
            if _canonical(labels.get(field)) != _canonical(source.get(field))
        ]
        if changed_fields or decision == "abstain":
            differences.append({
                "case_id": case_id,
                "query": source.get("query"),
                "decision": decision,
                "confidence": confidence,
                "changed_fields": changed_fields,
                "frozen_labels": {field: source.get(field) for field in LABEL_FIELDS},
                "reviewed_labels": labels,
                "rationale": row.get("rationale"),
                "policy_note": row.get("policy_note"),
                "adjudication_status": "pending",
            })

    return ({
        "schema_version": 1,
        "status": "ok" if not errors else "invalid",
        "review": str(review_path),
        "review_sha256": _sha256(review_path),
        "suite": str(suite_path),
        "suite_sha256": _sha256(suite_path),
        "reviewer_model": reviewer.get("model"),
        "review_count": len(reviews),
        "decision_counts": dict(sorted(decisions.items())),
        "difference_count": len(differences),
        "gold_write_allowed": False,
        "errors": errors,
    }, differences)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the S4 tune-only policy review")
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--differences", type=Path, required=True)
    parser.add_argument(
        "--validator",
        type=Path,
        default=Path(__file__).with_name("validate_intent_suite.py"),
    )
    args = parser.parse_args()
    report, differences = validate_policy_review(args.review, args.suite, args.validator)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.differences.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in differences),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
