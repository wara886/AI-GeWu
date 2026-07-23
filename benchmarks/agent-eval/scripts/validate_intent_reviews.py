#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


LABEL_FIELDS = (
    "expected_count",
    "expected_routes",
    "expected_dependencies",
    "expected_constraints",
    "expected_intent_constraints",
    "expected_confirmation_ids",
    "expected_clarification",
)
DECISIONS = {"accept", "revise", "reject", "abstain"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"review_dependency_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows = []
    errors = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            if not isinstance(value, dict):
                errors.append(f"{path}:{line_number}: expected a JSON object")
                continue
            value["__line__"] = line_number
            rows.append(value)
    return rows, errors


def _labels(case: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(case)
    normalized.setdefault("expected_intent_constraints", {})
    return {field: normalized[field] for field in LABEL_FIELDS}


def validate_reviews(
    candidate_path: Path,
    review_path: Path,
    expected_lane: str,
    validator_script: Path,
) -> Dict[str, Any]:
    validator = _load_module(validator_script)
    candidates, candidate_errors = _read_jsonl(candidate_path)
    reviews, review_errors = _read_jsonl(review_path)
    errors = candidate_errors + review_errors
    candidate_hash = _sha256(candidate_path)
    for candidate in candidates:
        candidate.pop("__line__", None)
    candidate_by_id = {row["case_id"]: row for row in candidates if "case_id" in row}
    seen = Counter(str(row.get("case_id", "")) for row in reviews)
    for case_id, count in seen.items():
        if case_id and count > 1:
            errors.append(f"duplicate review case_id: {case_id}")
    missing = sorted(set(candidate_by_id) - set(seen))
    extra = sorted(set(seen) - set(candidate_by_id))
    if missing:
        errors.append(f"missing review cases: {', '.join(missing)}")
    if extra:
        errors.append(f"unknown review cases: {', '.join(extra)}")

    for review in reviews:
        line_number = review.pop("__line__")
        case_id = str(review.get("case_id", ""))
        prefix = f"{review_path}:{line_number}:{case_id or 'unknown'}"
        if review.get("review_schema_version") != 1:
            errors.append(f"{prefix}: review_schema_version must be 1")
        if review.get("candidate_sha256") != candidate_hash:
            errors.append(f"{prefix}: candidate_sha256 mismatch")
        reviewer = review.get("reviewer")
        if not isinstance(reviewer, dict) or reviewer.get("lane") != expected_lane:
            errors.append(f"{prefix}: reviewer lane must be {expected_lane}")
        elif any(not isinstance(reviewer.get(field), str) or not reviewer[field].strip() for field in (
            "identity", "model", "independence_note"
        )):
            errors.append(f"{prefix}: reviewer identity/model/independence_note are required")
        decision = review.get("decision")
        if decision not in DECISIONS:
            errors.append(f"{prefix}: invalid decision")
        confidence = review.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
            errors.append(f"{prefix}: confidence must be between 0 and 1")
        if not isinstance(review.get("reviewed_at"), str) or not review["reviewed_at"].strip():
            errors.append(f"{prefix}: reviewed_at is required")
        issues = review.get("issues")
        if not isinstance(issues, list):
            errors.append(f"{prefix}: issues must be a list")
            issues = []
        elif any(
            not isinstance(issue, dict)
            or any(not isinstance(issue.get(field), str) or not issue[field].strip() for field in (
                "field", "code", "rationale"
            ))
            for issue in issues
        ):
            errors.append(f"{prefix}: each issue requires field/code/rationale")
        if decision == "accept" and issues:
            errors.append(f"{prefix}: accepted review must not contain issues")
        if decision in {"revise", "reject", "abstain"} and not issues:
            errors.append(f"{prefix}: non-accept decision requires at least one issue")

        labels = review.get("reviewed_labels")
        if not isinstance(labels, dict) or set(labels) != set(LABEL_FIELDS):
            errors.append(f"{prefix}: reviewed_labels must contain exactly the required label fields")
            continue
        candidate = candidate_by_id.get(case_id)
        if not candidate:
            continue
        normalized = dict(candidate)
        normalized.update(labels)
        case_errors = validator.validate_case(normalized, "candidate")
        errors.extend(f"{prefix}: {message}" for message in case_errors)
        changed = labels != _labels(candidate)
        if decision == "accept" and changed:
            errors.append(f"{prefix}: accepted labels differ from the candidate")
        if decision == "revise" and not changed:
            errors.append(f"{prefix}: revised labels do not differ from the candidate")

    decision_counts = Counter(str(row.get("decision", "missing")) for row in reviews)
    return {
        "schema_version": 1,
        "status": "ok" if not errors else "invalid",
        "candidate": str(candidate_path),
        "candidate_sha256": candidate_hash,
        "review": str(review_path),
        "review_sha256": _sha256(review_path),
        "expected_lane": expected_lane,
        "candidate_count": len(candidates),
        "review_count": len(reviews),
        "decision_counts": dict(sorted(decision_counts.items())),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a complete independent intent review lane")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--expected-lane", choices=("A", "B", "adjudicator"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--validator",
        type=Path,
        default=Path(__file__).with_name("validate_intent_suite.py"),
    )
    args = parser.parse_args()
    report = validate_reviews(args.candidate, args.review, args.expected_lane, args.validator)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
