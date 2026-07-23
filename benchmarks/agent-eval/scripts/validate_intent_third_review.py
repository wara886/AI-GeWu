#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


EXPECTED_IDS = {
    "intent-s3a-024",
    "intent-s3a-051",
    "intent-s3a-058",
    "intent-s3a-079",
    "intent-s3a-088",
    "intent-s3a-090",
    "intent-s3a-115",
}
GPT_FAMILY_RE = re.compile(r"(?:^|[^a-z])(gpt|openai|codex)(?:[^a-z]|$)", re.IGNORECASE)


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"third_review_dependency_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_third_review(
    review_path: Path,
    validator_script: Path,
    allow_same_family: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    try:
        payload = json.loads(review_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "schema_version": 1,
            "status": "invalid",
            "review": str(review_path),
            "errors": [f"cannot read third review: {exc}"],
        }
    if not isinstance(payload, dict):
        return {
            "schema_version": 1,
            "status": "invalid",
            "review": str(review_path),
            "errors": ["third review must be a JSON object"],
        }
    if payload.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    reviewer = payload.get("reviewer")
    if not isinstance(reviewer, dict):
        errors.append("reviewer must be an object")
        reviewer = {}
    for field in ("identity", "model", "independence_note"):
        if not isinstance(reviewer.get(field), str) or not reviewer[field].strip():
            errors.append(f"reviewer.{field} is required")
    model_identity = f"{reviewer.get('identity', '')} {reviewer.get('model', '')}"
    same_family = bool(GPT_FAMILY_RE.search(model_identity))
    if same_family and not allow_same_family:
        errors.append("Reviewer C must be heterogeneous and cannot use GPT/OpenAI/Codex family")

    reviews = payload.get("reviews")
    if not isinstance(reviews, list):
        errors.append("reviews must be a list")
        reviews = []
    seen = Counter(str(row.get("case_id", "")) for row in reviews if isinstance(row, dict))
    duplicates = sorted(case_id for case_id, count in seen.items() if case_id and count > 1)
    if duplicates:
        errors.append(f"duplicate case IDs: {', '.join(duplicates)}")
    missing = sorted(EXPECTED_IDS - set(seen))
    extra = sorted(set(seen) - EXPECTED_IDS)
    if missing:
        errors.append(f"missing cases: {', '.join(missing)}")
    if extra:
        errors.append(f"unexpected cases: {', '.join(extra)}")

    validator = _load_module(validator_script)
    decisions = Counter()
    for index, row in enumerate(reviews, start=1):
        if not isinstance(row, dict):
            errors.append(f"review {index}: expected an object")
            continue
        case_id = str(row.get("case_id", ""))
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
        if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
            errors.append(f"{prefix}: rationale is required")
        labels = row.get("reviewed_labels")
        if not isinstance(labels, dict):
            errors.append(f"{prefix}: reviewed_labels must be an object")
            continue
        synthetic_case = {
            "case_id": case_id,
            "query": "third-review validation placeholder",
            "difficulty": "hard",
            "tags": ["third_review"],
            **labels,
        }
        errors.extend(f"{prefix}: {message}" for message in validator.validate_case(synthetic_case, "bare"))

    return {
        "schema_version": 1,
        "status": "ok" if not errors else "invalid",
        "review": str(review_path),
        "review_sha256": _sha256(review_path),
        "reviewer_model": reviewer.get("model"),
        "same_family_reviewer": same_family,
        "same_family_override_applied": same_family and allow_same_family,
        "review_count": len(reviews),
        "decision_counts": dict(sorted(decisions.items())),
        "all_cases_resolved": not errors and decisions.get("abstain", 0) == 0,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate heterogeneous Reviewer C output")
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--allow-same-family",
        action="store_true",
        help="Apply the user-authorized S3 Reviewer C protocol override",
    )
    parser.add_argument(
        "--validator",
        type=Path,
        default=Path(__file__).with_name("validate_intent_suite.py"),
    )
    args = parser.parse_args()
    report = validate_third_review(args.review, args.validator, args.allow_same_family)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
