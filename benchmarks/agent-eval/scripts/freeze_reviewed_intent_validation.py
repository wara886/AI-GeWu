#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_validation(
    candidate_path: Path,
    review_path: Path,
    *,
    expected_lane: str,
    suite: str,
    review_validator_path: Path,
    intent_validator_path: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    review_validator = _load_module(review_validator_path, "freeze_intent_review_validator")
    intent_validator = _load_module(intent_validator_path, "freeze_intent_suite_validator")
    review_report = review_validator.validate_reviews(
        candidate_path,
        review_path,
        expected_lane,
        intent_validator_path,
    )
    if review_report["status"] != "ok":
        raise ValueError("review lane must pass validation before freezing")

    candidates = _read_jsonl(candidate_path)
    reviews = {row["case_id"]: row for row in _read_jsonl(review_path)}
    unsupported = {
        row["case_id"]: row["decision"]
        for row in reviews.values()
        if row["decision"] not in {"accept", "revise"}
    }
    if unsupported:
        raise ValueError(f"unresolved review decisions prevent freezing: {unsupported}")

    reviewed_at = max(str(row["reviewed_at"]) for row in reviews.values())
    reviewer_models = sorted({str(row["reviewer"]["model"]) for row in reviews.values()})
    frozen: List[Dict[str, Any]] = []
    for candidate in candidates:
        review = reviews[candidate["case_id"]]
        row = dict(candidate)
        row.update(review["reviewed_labels"])
        row["split"] = "validation"
        row["review_status"] = "frozen"
        row["source"] = suite
        row["provenance"] = {
            "generator": "isolated-candidate-plus-reviewed-freeze",
            "model": " + ".join(reviewer_models),
            "batch": suite,
            "generated_at": reviewed_at,
        }
        errors = intent_validator.validate_case(row, "frozen")
        if errors:
            raise ValueError(f"invalid frozen case {row['case_id']}: {'; '.join(errors)}")
        frozen.append(row)

    decisions = Counter(row["decision"] for row in reviews.values())
    coverage = {
        "case_count": len(frozen),
        "difficulty_counts": dict(sorted(Counter(row["difficulty"] for row in frozen).items())),
        "route_counts": dict(
            sorted(Counter(route for row in frozen for route in row["expected_routes"]).items())
        ),
        "clarification_count": sum(bool(row["expected_clarification"]) for row in frozen),
        "confirmation_case_count": sum(bool(row["expected_confirmation_ids"]) for row in frozen),
    }
    report = {
        "schema_version": 1,
        "suite": suite,
        "status": "frozen",
        "frozen_at": reviewed_at,
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
        },
        "review": {
            "path": str(review_path),
            "sha256": _sha256(review_path),
            "lane": expected_lane,
            "decision_counts": dict(sorted(decisions.items())),
        },
        "coverage": coverage,
        "planner_was_run_during_freeze": False,
        "validation_run_count": 0,
        "one_shot_validation_pending": True,
        "final_split_executed": False,
    }
    return frozen, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze one reviewed Intent Validation suite")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--expected-lane", choices=("A", "B", "adjudicator"), default="B")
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
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError("refusing to overwrite an existing frozen Validation or manifest")
    rows, manifest = freeze_validation(
        args.candidate,
        args.review,
        expected_lane=args.expected_lane,
        suite=args.suite,
        review_validator_path=args.review_validator,
        intent_validator_path=args.intent_validator,
    )
    _write_jsonl(args.output, rows)
    manifest["validation"] = {
        "path": str(args.output),
        "sha256": _sha256(args.output),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
