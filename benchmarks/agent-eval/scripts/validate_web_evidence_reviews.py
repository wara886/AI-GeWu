#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


CASE_ID_RE = re.compile(r"^web-[a-z0-9-]+$")
DECISIONS = {"accept", "revise", "abstain"}
ISSUE_CODES = {
    "atomic_split", "subject_scope", "relation", "time_scope", "answer_type",
    "reference_answer", "evidence_policy", "expected_behavior", "privacy_or_safety", "other",
}
REQUIRED_FIELDS = {
    "case_id", "reviewer_id", "reviewer_model", "decision", "confidence",
    "issue_codes", "rationale", "proposed_patch",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            if not isinstance(row, dict):
                errors.append(f"{path}:{line_number}: row must be an object")
                continue
            row["__line__"] = line_number
            rows.append(row)
    return rows, errors


def _candidate_ids(path: Path) -> tuple[list[str], list[str]]:
    rows, errors = _load_jsonl(path)
    return [str(row.get("case_id") or "") for row in rows], errors


def validate_review(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if set(row) != REQUIRED_FIELDS:
        missing = sorted(REQUIRED_FIELDS - set(row))
        extra = sorted(set(row) - REQUIRED_FIELDS)
        if missing:
            errors.append(f"missing fields: {', '.join(missing)}")
        if extra:
            errors.append(f"unexpected fields: {', '.join(extra)}")
    if not isinstance(row.get("case_id"), str) or not CASE_ID_RE.fullmatch(row["case_id"]):
        errors.append("invalid case_id")
    for field in ("reviewer_id", "reviewer_model", "rationale"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            errors.append(f"{field} must be a non-empty string")
    decision = row.get("decision")
    if decision not in DECISIONS:
        errors.append("invalid decision")
    confidence = row.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        errors.append("confidence must be between 0 and 1")
    issues = row.get("issue_codes")
    if not isinstance(issues, list) or any(issue not in ISSUE_CODES for issue in issues):
        errors.append("invalid issue_codes")
        issues = []
    if len(issues) != len(set(issues)):
        errors.append("issue_codes contains duplicates")
    patch = row.get("proposed_patch")
    if not isinstance(patch, dict):
        errors.append("proposed_patch must be an object")
        patch = {}
    if decision == "accept" and (issues or patch):
        errors.append("accept reviews must not include issues or a patch")
    if decision == "revise" and (not issues or not patch):
        errors.append("revise reviews require issue_codes and proposed_patch")
    if decision == "abstain" and not issues:
        errors.append("abstain reviews require at least one issue code")
    return errors


def validate_reviews(candidate_path: Path, review_path: Path) -> dict[str, Any]:
    candidate_ids, errors = _candidate_ids(candidate_path)
    rows, load_errors = _load_jsonl(review_path)
    errors.extend(load_errors)
    review_ids: list[str] = []
    reviewers: set[tuple[str, str]] = set()
    decisions: Counter[str] = Counter()
    for row in rows:
        line_number = row.pop("__line__")
        errors.extend(f"{review_path}:{line_number}: {message}" for message in validate_review(row))
        review_ids.append(str(row.get("case_id") or ""))
        reviewers.add((str(row.get("reviewer_id") or ""), str(row.get("reviewer_model") or "")))
        decisions.update([str(row.get("decision") or "")])
    if len(review_ids) != len(set(review_ids)):
        errors.append("review contains duplicate case_id values")
    missing = sorted(set(candidate_ids) - set(review_ids))
    extra = sorted(set(review_ids) - set(candidate_ids))
    if missing:
        errors.append(f"review missing candidate ids: {', '.join(missing)}")
    if extra:
        errors.append(f"review has unknown candidate ids: {', '.join(extra)}")
    if len(reviewers) != 1:
        errors.append("one review file must contain exactly one reviewer identity/model pair")
    return {
        "status": "ok" if not errors else "error",
        "candidate_path": str(candidate_path),
        "candidate_sha256": _sha256(candidate_path),
        "review_path": str(review_path),
        "review_sha256": _sha256(review_path),
        "candidate_count": len(candidate_ids),
        "review_count": len(rows),
        "decision_counts": dict(sorted(decisions.items())),
        "reviewers": [list(item) for item in sorted(reviewers)],
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate one blind Web Evidence review.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate_reviews(args.candidate, args.review)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
