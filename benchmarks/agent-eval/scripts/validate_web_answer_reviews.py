#!/usr/bin/env python3
"""Validate isolated semantic reviews for generated Web answers."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


DECISIONS = {"accept", "revise", "abstain"}
SUPPORT = {"supported", "partial", "unsupported", "abstained", "missing"}
FIELDS = {
    "answer_id", "reviewer_id", "reviewer_model", "decision", "confidence",
    "completeness", "relevance", "faithfulness", "atomic_reviews",
    "conflict_disclosed", "freshness_calibrated", "rationale",
}
SCORE_FIELDS = {"score", "confidence", "rationale"}
ATOMIC_FIELDS = {
    "atomic_id", "support_status", "supported_source_urls", "unsupported_claims", "rationale",
}


def _load(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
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


def _score_errors(value: Any, field: str) -> list[str]:
    if not isinstance(value, dict) or set(value) != SCORE_FIELDS:
        return [f"{field} has an invalid field set"]
    errors = []
    for key in ("score", "confidence"):
        score = value.get(key)
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0 <= score <= 1:
            errors.append(f"{field}.{key} must be in [0, 1]")
    if not isinstance(value.get("rationale"), str) or not value["rationale"].strip():
        errors.append(f"{field}.rationale must be non-empty")
    return errors


def validate_review(review: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if set(review) != FIELDS:
        errors.append("review has an invalid field set")
    if review.get("answer_id") != candidate.get("answer_id"):
        errors.append("answer_id mismatch")
    for field in ("reviewer_id", "reviewer_model", "rationale"):
        if not isinstance(review.get(field), str) or not review[field].strip():
            errors.append(f"{field} must be non-empty")
    if review.get("decision") not in DECISIONS:
        errors.append("invalid decision")
    confidence = review.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        errors.append("confidence must be in [0, 1]")
    for field in ("completeness", "relevance", "faithfulness"):
        errors.extend(_score_errors(review.get(field), field))
    for field in ("conflict_disclosed", "freshness_calibrated"):
        if not isinstance(review.get(field), bool):
            errors.append(f"{field} must be boolean")

    expected = {str(item.get("id") or ""): item for item in candidate.get("atomic_questions") or []}
    source_urls: dict[str, set[str]] = {}
    for source in candidate.get("sources") or []:
        source_urls.setdefault(str(source.get("atomic_question_id") or ""), set()).add(str(source.get("url") or ""))
    atomic_reviews = review.get("atomic_reviews")
    if not isinstance(atomic_reviews, list):
        errors.append("atomic_reviews must be a list")
        atomic_reviews = []
    seen: list[str] = []
    has_failure = False
    for item in atomic_reviews:
        if not isinstance(item, dict) or set(item) != ATOMIC_FIELDS:
            errors.append("atomic review has an invalid field set")
            continue
        atomic_id = str(item.get("atomic_id") or "")
        seen.append(atomic_id)
        status = item.get("support_status")
        if status not in SUPPORT:
            errors.append(f"{atomic_id}: invalid support_status")
        urls = item.get("supported_source_urls")
        if not isinstance(urls, list) or len(urls) != len(set(urls)):
            errors.append(f"{atomic_id}: supported_source_urls must be a unique list")
            urls = []
        if any(url not in source_urls.get(atomic_id, set()) for url in urls):
            errors.append(f"{atomic_id}: supported URL is not evidence for this atomic question")
        claims = item.get("unsupported_claims")
        if not isinstance(claims, list) or any(not isinstance(claim, str) or not claim.strip() for claim in claims):
            errors.append(f"{atomic_id}: unsupported_claims must contain non-empty strings")
            claims = []
        if not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
            errors.append(f"{atomic_id}: rationale must be non-empty")
        if status == "supported" and (not urls or claims):
            errors.append(f"{atomic_id}: supported requires evidence URLs and no unsupported claims")
        if status in {"unsupported", "missing"} and not claims:
            errors.append(f"{atomic_id}: {status} requires unsupported_claims")
        behavior = str((expected.get(atomic_id) or {}).get("expected_behavior") or "")
        if behavior == "must_abstain" and status != "abstained":
            errors.append(f"{atomic_id}: must_abstain requires an abstained answer")
        if behavior == "answer" and status == "abstained":
            errors.append(f"{atomic_id}: answer behavior cannot be abstained")
            has_failure = True
        if status in {"partial", "unsupported", "missing"} or claims:
            has_failure = True
    if len(seen) != len(set(seen)):
        errors.append("atomic_reviews contains duplicate atomic_id values")
    if set(seen) != set(expected):
        errors.append("atomic_reviews must cover every candidate atomic question exactly once")
    if review.get("decision") == "accept" and has_failure:
        errors.append("accept cannot contain partial, unsupported, missing, or unsupported claims")
    return errors


def validate_files(
    candidate_path: Path,
    review_path: Path,
    *,
    allow_composite_reviewers: bool = False,
) -> dict[str, Any]:
    candidates, errors = _load(candidate_path)
    reviews, review_errors = _load(review_path)
    errors.extend(review_errors)
    candidate_map = {str(item.get("answer_id") or ""): item for item in candidates}
    review_ids: list[str] = []
    reviewers: set[tuple[str, str]] = set()
    decisions: Counter[str] = Counter()
    support: Counter[str] = Counter()
    scores = {name: [] for name in ("completeness", "relevance", "faithfulness")}
    for review in reviews:
        line_number = review.pop("__line__")
        answer_id = str(review.get("answer_id") or "")
        review_ids.append(answer_id)
        reviewers.add((str(review.get("reviewer_id") or ""), str(review.get("reviewer_model") or "")))
        decisions.update([str(review.get("decision") or "")])
        for item in review.get("atomic_reviews") or []:
            if isinstance(item, dict):
                support.update([str(item.get("support_status") or "")])
        for name in scores:
            if isinstance(review.get(name), dict) and isinstance(review[name].get("score"), (int, float)):
                scores[name].append(float(review[name]["score"]))
        candidate = candidate_map.get(answer_id)
        if candidate is None:
            errors.append(f"{review_path}:{line_number}: unknown answer_id {answer_id}")
            continue
        errors.extend(f"{review_path}:{line_number}: {message}" for message in validate_review(review, candidate))
    if len(candidate_map) != len(candidates):
        errors.append("candidate answer_id values must be unique")
    if len(review_ids) != len(set(review_ids)):
        errors.append("review answer_id values must be unique")
    missing = sorted(set(candidate_map) - set(review_ids))
    if missing:
        errors.append(f"missing reviews: {', '.join(missing)}")
    if len(reviewers) != 1 and not allow_composite_reviewers:
        errors.append("one review file must contain exactly one isolated reviewer identity/model pair")
    return {
        "status": "ok" if not errors else "error",
        "candidate_count": len(candidates),
        "review_count": len(reviews),
        "decision_counts": dict(sorted(decisions.items())),
        "atomic_support_counts": dict(sorted(support.items())),
        "mean_scores": {
            name: round(sum(values) / len(values), 6) if values else None for name, values in scores.items()
        },
        "reviewers": [list(item) for item in sorted(reviewers)],
        "review_mode": "composite_overlay" if allow_composite_reviewers else "isolated",
        "candidate_sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "final_split_executed": False,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate one isolated Web answer semantic review.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--allow-composite-reviewers",
        action="store_true",
        help="Allow a deterministic answer_id overlay while preserving every source reviewer identity.",
    )
    args = parser.parse_args()
    report = validate_files(
        args.candidates,
        args.reviews,
        allow_composite_reviewers=bool(args.allow_composite_reviewers),
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
