#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


EXPECTED_COUNT = 40


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(rows: list[dict[str, Any]], fields: tuple[str, str], label: str) -> dict[str, str]:
    values = {(str(row.get(fields[0]) or ""), str(row.get(fields[1]) or "")) for row in rows}
    if len(values) != 1 or any(not item for item in next(iter(values))):
        raise ValueError(f"{label} must have exactly one non-empty identity")
    value = next(iter(values))
    return {fields[0]: value[0], fields[1]: value[1]}


def freeze(rows: list[dict[str, Any]], resolutions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(rows) != EXPECTED_COUNT or len({row["case_id"] for row in rows}) != EXPECTED_COUNT:
        raise ValueError(f"Tune v2 requires exactly {EXPECTED_COUNT} unique cases")
    eligible = {row["case_id"] for row in resolutions if row.get("eligible_for_freeze")}
    if eligible != {row["case_id"] for row in rows}:
        raise ValueError("every adjudicated Tune v2 case must be eligible before freezing")
    frozen = []
    for source in sorted(rows, key=lambda row: row["case_id"]):
        row = copy.deepcopy(source)
        row["split"] = "tune"
        row["review_status"] = "frozen"
        frozen.append(row)
    return frozen


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze Web Generalization Tune v2 as a tune-only suite.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--resolution", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--novelty-report", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--review-c", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    dataset = _load(args.dataset)
    resolutions = _load(args.resolution)
    candidates = _load(args.candidate)
    review_a = _load(args.review_a)
    review_b = _load(args.review_b)
    review_c = _load(args.review_c)
    frozen = freeze(dataset, resolutions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in frozen),
        encoding="utf-8",
    )
    manifest = {
        "status": "frozen_web_generalization_tune_v2",
        "case_count": len(frozen),
        "atomic_question_count": sum(len(row["atomic_questions"]) for row in frozen),
        "difficulty_counts": dict(sorted(Counter(row["difficulty"] for row in frozen).items())),
        "file": {"path": str(args.output), "sha256": _sha(args.output)},
        "provenance": {
            "generator": _identity(
                [row["provenance"] for row in candidates], ("generator", "model"), "generator"
            ),
            "reviewer_a": _identity(review_a, ("reviewer_id", "reviewer_model"), "reviewer A"),
            "reviewer_b": _identity(review_b, ("reviewer_id", "reviewer_model"), "reviewer B"),
            "reviewer_c": _identity(review_c, ("reviewer_id", "reviewer_model"), "reviewer C"),
        },
        "source_sha256": {
            "candidate": _sha(args.candidate),
            "adjudicated_dataset": _sha(args.dataset),
            "resolution": _sha(args.resolution),
            "novelty_report": _sha(args.novelty_report),
            "reviewer_a": _sha(args.review_a),
            "reviewer_b": _sha(args.review_b),
            "reviewer_c": _sha(args.review_c),
        },
        "validation_split_created": False,
        "final_split_executed": False,
        "product_chain_executed": False,
        "same_family_reviewer_limitation": True,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
