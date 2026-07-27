#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


PAPER_ID_RE = re.compile(r"^paper-s3-[a-z0-9-]+$")
DECISIONS = {"accept", "revise", "abstain"}
RELEVANCE = {"high", "medium", "low", "out_of_scope", "insufficient_evidence"}
ROLES = {"frontier", "formal", "both", "neither", "insufficient_evidence"}
EXCLUSIONS = {
    "off_topic", "incidental_keyword", "medical_imaging_only", "not_agent_research",
    "retracted", "duplicate", "no_lawful_pdf", "unverified_peer_review",
    "stale_without_formal_value", "insufficient_metadata", "other",
}
ISSUES = {
    "track", "metadata", "topic_scope", "publication_type", "peer_review",
    "venue_quality", "retraction", "open_access", "duplicate", "recency", "other",
}
FIELDS = {
    "paper_id", "reviewer_id", "reviewer_model", "decision", "confidence",
    "topic_relevance", "selection_role", "exclusion_reasons", "issue_codes",
    "rationale", "proposed_patch",
}


def _load(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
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


def validate_review(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if set(row) != FIELDS:
        missing = sorted(FIELDS - set(row))
        extra = sorted(set(row) - FIELDS)
        if missing:
            errors.append(f"missing fields: {', '.join(missing)}")
        if extra:
            errors.append(f"unexpected fields: {', '.join(extra)}")
    if not isinstance(row.get("paper_id"), str) or not PAPER_ID_RE.fullmatch(row["paper_id"]):
        errors.append("invalid paper_id")
    for field in ("reviewer_id", "reviewer_model", "rationale"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            errors.append(f"{field} must be non-empty")
    if row.get("decision") not in DECISIONS:
        errors.append("invalid decision")
    confidence = row.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        errors.append("confidence must be in [0, 1]")
    if row.get("topic_relevance") not in RELEVANCE:
        errors.append("invalid topic_relevance")
    if row.get("selection_role") not in ROLES:
        errors.append("invalid selection_role")
    for field, allowed in (("exclusion_reasons", EXCLUSIONS), ("issue_codes", ISSUES)):
        values = row.get(field)
        if not isinstance(values, list) or any(value not in allowed for value in values):
            errors.append(f"invalid {field}")
        elif len(values) != len(set(values)):
            errors.append(f"duplicate {field}")
    if not isinstance(row.get("proposed_patch"), dict):
        errors.append("proposed_patch must be an object")
    if row.get("decision") == "accept" and row.get("proposed_patch"):
        errors.append("accept review cannot include proposed_patch")
    if row.get("decision") == "abstain" and "insufficient_evidence" not in {
        row.get("topic_relevance"), row.get("selection_role")
    }:
        errors.append("abstain requires at least one insufficient_evidence label")
    return errors


def validate_files(candidate_path: Path, review_path: Path, expected_count: int | None = None) -> dict[str, Any]:
    candidates, errors = _load(candidate_path)
    reviews, review_errors = _load(review_path)
    errors.extend(review_errors)
    candidate_ids = [str(row.get("paper_id") or "") for row in candidates]
    review_ids: list[str] = []
    for row in reviews:
        line_number = row.pop("__line__")
        errors.extend(f"{review_path}:{line_number}: {message}" for message in validate_review(row))
        review_ids.append(str(row.get("paper_id") or ""))
    for rows, label in ((candidate_ids, "candidate"), (review_ids, "review")):
        for value, count in Counter(rows).items():
            if value and count > 1:
                errors.append(f"duplicate {label} paper_id: {value}")
    missing = sorted(set(candidate_ids) - set(review_ids))
    extra = sorted(set(review_ids) - set(candidate_ids))
    if missing:
        errors.append(f"missing reviews: {', '.join(missing[:10])}" + (" ..." if len(missing) > 10 else ""))
    if extra:
        errors.append(f"unknown review ids: {', '.join(extra[:10])}" + (" ..." if len(extra) > 10 else ""))
    if expected_count is not None and len(reviews) != expected_count:
        errors.append(f"expected {expected_count} reviews, got {len(reviews)}")
    return {
        "status": "ok" if not errors else "error",
        "candidate_count": len(candidates),
        "review_count": len(reviews),
        "decision_counts": dict(sorted(Counter(str(row.get("decision") or "") for row in reviews).items())),
        "topic_relevance_counts": dict(sorted(Counter(str(row.get("topic_relevance") or "") for row in reviews).items())),
        "selection_role_counts": dict(sorted(Counter(str(row.get("selection_role") or "") for row in reviews).items())),
        "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate one isolated Paper Selection review file.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate_files(args.candidates, args.reviews, args.expected_count)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
