#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"comparison_dependency_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _cohen_kappa(values_a: Sequence[str], values_b: Sequence[str]) -> float | None:
    if len(values_a) != len(values_b) or not values_a:
        return None
    count = len(values_a)
    observed = sum(a == b for a, b in zip(values_a, values_b)) / count
    freq_a = Counter(values_a)
    freq_b = Counter(values_b)
    expected = sum((freq_a[label] / count) * (freq_b[label] / count) for label in set(freq_a) | set(freq_b))
    if expected == 1:
        return 1.0 if observed == 1 else None
    return round((observed - expected) / (1 - expected), 4)


def compare_reviews(
    candidate_path: Path,
    review_a_path: Path,
    review_b_path: Path,
    review_validator_script: Path,
    intent_validator_script: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    review_validator = _load_module(review_validator_script)
    validation_a = review_validator.validate_reviews(
        candidate_path, review_a_path, "A", intent_validator_script
    )
    validation_b = review_validator.validate_reviews(
        candidate_path, review_b_path, "B", intent_validator_script
    )
    if validation_a["status"] != "ok" or validation_b["status"] != "ok":
        raise ValueError("both review lanes must pass validation before comparison")
    candidates = {row["case_id"]: row for row in _read_jsonl(candidate_path)}
    reviews_a = {row["case_id"]: row for row in _read_jsonl(review_a_path)}
    reviews_b = {row["case_id"]: row for row in _read_jsonl(review_b_path)}
    field_values_a: Dict[str, List[str]] = {field: [] for field in LABEL_FIELDS}
    field_values_b: Dict[str, List[str]] = {field: [] for field in LABEL_FIELDS}
    field_agreement = Counter()
    disagreements = []
    for case_id in sorted(candidates):
        review_a = reviews_a[case_id]
        review_b = reviews_b[case_id]
        different_fields = []
        for field in LABEL_FIELDS:
            value_a = _canonical(review_a["reviewed_labels"][field])
            value_b = _canonical(review_b["reviewed_labels"][field])
            field_values_a[field].append(value_a)
            field_values_b[field].append(value_b)
            if value_a == value_b:
                field_agreement[field] += 1
            else:
                different_fields.append(field)
        if different_fields or review_a["decision"] in {"reject", "abstain"} or review_b["decision"] in {
            "reject", "abstain"
        }:
            disagreements.append({
                "case_id": case_id,
                "query": candidates[case_id]["query"],
                "different_fields": different_fields,
                "review_a": review_a,
                "review_b": review_b,
                "adjudication_status": "pending",
            })

    count = len(candidates)
    fields = {
        field: {
            "agreement": round(field_agreement[field] / count, 4) if count else 0.0,
            "cohen_kappa": _cohen_kappa(field_values_a[field], field_values_b[field]),
        }
        for field in LABEL_FIELDS
    }
    report = {
        "schema_version": 1,
        "status": "needs_adjudication" if disagreements else "agreed",
        "candidate_sha256": validation_a["candidate_sha256"],
        "review_a_sha256": validation_a["review_sha256"],
        "review_b_sha256": validation_b["review_sha256"],
        "case_count": count,
        "disagreement_count": len(disagreements),
        "full_case_agreement": round((count - len(disagreements)) / count, 4) if count else 0.0,
        "fields": fields,
    }
    return report, disagreements


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two validated blind intent review lanes")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disagreements", type=Path, required=True)
    parser.add_argument(
        "--review-validator",
        type=Path,
        default=Path(__file__).with_name("validate_intent_reviews.py"),
    )
    parser.add_argument(
        "--intent-validator",
        type=Path,
        default=Path(__file__).with_name("validate_intent_suite.py"),
    )
    args = parser.parse_args()
    report, disagreements = compare_reviews(
        args.candidate,
        args.review_a,
        args.review_b,
        args.review_validator,
        args.intent_validator,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.disagreements.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in disagreements),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
