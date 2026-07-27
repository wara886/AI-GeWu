#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


DECISIONS = {
    "accept", "retry_targeted", "expected_gap", "pending_dependency",
    "skipped_policy", "revise_policy", "abstain",
}
LABELS = {"supports", "refutes", "context_only", "irrelevant"}
REQUIRED_FIELDS = {
    "snapshot_id", "reviewer_id", "reviewer_model", "decision", "confidence",
    "accepted_source_urls", "rejected_source_urls", "evidence_labels", "rationale", "policy_revision",
}


def _load(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows = []
    errors = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            row["__line__"] = line_number
            rows.append(row)
    return rows, errors


def validate_review(review: dict[str, Any], snapshot: dict[str, Any]) -> list[str]:
    errors = []
    if set(review) != REQUIRED_FIELDS:
        errors.append("review has an invalid field set")
    if review.get("snapshot_id") != snapshot.get("snapshot_id"):
        errors.append("snapshot_id mismatch")
    for field in ("reviewer_id", "reviewer_model", "rationale"):
        if not isinstance(review.get(field), str) or not review[field].strip():
            errors.append(f"{field} must be non-empty")
    decision = review.get("decision")
    if decision not in DECISIONS:
        errors.append("invalid decision")
    confidence = review.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        errors.append("confidence must be between 0 and 1")
    source_urls = {source["url"] for source in snapshot.get("sources", [])}
    accepted = review.get("accepted_source_urls")
    rejected = review.get("rejected_source_urls")
    labels = review.get("evidence_labels")
    if not isinstance(accepted, list) or len(accepted) != len(set(accepted)) or any(url not in source_urls for url in accepted):
        errors.append("accepted_source_urls must be a unique subset of snapshot sources")
        accepted = []
    if not isinstance(rejected, list) or len(rejected) != len(set(rejected)) or any(url not in source_urls for url in rejected):
        errors.append("rejected_source_urls must be a unique subset of snapshot sources")
        rejected = []
    if set(accepted) & set(rejected):
        errors.append("accepted and rejected source URLs must be disjoint")
    if not isinstance(labels, dict) or set(labels) != source_urls or any(value not in LABELS for value in labels.values()):
        errors.append("evidence_labels must classify every snapshot source URL")
        labels = {}
    if set(accepted) | set(rejected) != source_urls:
        errors.append("accepted/rejected lists must partition all snapshot sources")
    if any(labels.get(url) not in {"supports", "refutes"} for url in accepted):
        errors.append("accepted sources must be labeled supports or refutes")
    if any(labels.get(url) in {"supports", "refutes"} for url in rejected):
        errors.append("rejected sources must be context_only or irrelevant")
    policy_revision = review.get("policy_revision")
    if not isinstance(policy_revision, dict):
        errors.append("policy_revision must be an object")
        policy_revision = {}
    if decision == "revise_policy" and not policy_revision:
        errors.append("revise_policy requires a policy_revision")
    if decision != "revise_policy" and policy_revision:
        errors.append("only revise_policy may include policy_revision")
    status = snapshot.get("capture_status")
    if decision == "skipped_policy" and status != "skipped_policy":
        errors.append("skipped_policy decision requires a skipped snapshot")
    if status == "skipped_policy" and decision != "skipped_policy":
        errors.append("skipped snapshot requires skipped_policy decision")
    if decision == "pending_dependency" and status != "pending_dependency":
        errors.append("pending_dependency decision requires matching snapshot status")
    if status == "pending_dependency" and decision != "pending_dependency":
        errors.append("pending dependency snapshot requires matching decision")
    if decision == "expected_gap" and snapshot.get("expected_behavior") != "partial_or_abstain":
        errors.append("expected_gap is only valid for partial_or_abstain behavior")
    if decision == "accept":
        supported_count = sum(labels.get(url) in {"supports", "refutes"} for url in accepted)
        if supported_count < int(snapshot.get("required_min_sources") or 0):
            errors.append("accept does not meet required supporting source count")
    return errors


def validate_file(snapshot_path: Path, review_path: Path) -> dict[str, Any]:
    snapshots, errors = _load(snapshot_path)
    reviews, review_errors = _load(review_path)
    errors.extend(review_errors)
    snapshot_map = {row["snapshot_id"]: row for row in snapshots}
    review_ids = []
    reviewers = set()
    decisions: Counter[str] = Counter()
    for review in reviews:
        line_number = review.pop("__line__")
        snapshot_id = str(review.get("snapshot_id") or "")
        review_ids.append(snapshot_id)
        reviewers.add((str(review.get("reviewer_id") or ""), str(review.get("reviewer_model") or "")))
        decisions.update([str(review.get("decision") or "")])
        snapshot = snapshot_map.get(snapshot_id)
        if snapshot is None:
            errors.append(f"{review_path}:{line_number}: unknown snapshot_id {snapshot_id}")
            continue
        errors.extend(f"{review_path}:{line_number}: {message}" for message in validate_review(review, snapshot))
    if len(review_ids) != len(set(review_ids)):
        errors.append("duplicate snapshot review")
    missing = sorted(set(snapshot_map) - set(review_ids))
    if missing:
        errors.append(f"missing snapshot reviews: {', '.join(missing)}")
    if len(reviewers) != 1:
        errors.append("one file must contain exactly one reviewer identity/model pair")
    return {
        "status": "ok" if not errors else "error",
        "snapshot_count": len(snapshots),
        "review_count": len(reviews),
        "snapshot_sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
        "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "decision_counts": dict(sorted(decisions.items())),
        "reviewers": [list(item) for item in sorted(reviewers)],
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate one semantic Web Snapshot review.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate_file(args.snapshot, args.review)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
