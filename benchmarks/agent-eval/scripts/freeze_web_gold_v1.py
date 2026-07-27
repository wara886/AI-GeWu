#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SEED = "web-s3-gold-v1-20260723"
QUOTAS = {
    "easy": {"tune": 3, "validation": 2, "final": 2},
    "medium": {"tune": 8, "validation": 7, "final": 6},
    "hard": {"tune": 9, "validation": 6, "final": 7},
}
BLOCKING = {"retry_targeted", "pending_dependency", "abstain", "revise_policy"}


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_splits(cases: list[dict[str, Any]], resolution_rows: list[dict[str, Any]]) -> dict[str, str]:
    decisions: dict[str, list[str]] = defaultdict(list)
    for row in resolution_rows:
        decisions[row["case_id"]].append(row["final_decision"])
    complete = [
        case for case in cases
        if decisions.get(case["case_id"])
        and all(decision not in BLOCKING for decision in decisions[case["case_id"]])
    ]
    if len(complete) != 50:
        raise ValueError(f"Web Gold v1 requires exactly 50 complete cases, got {len(complete)}")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in complete:
        grouped[case["difficulty"]].append(case)
    assignments = {}
    for difficulty, quotas in QUOTAS.items():
        ordered = sorted(
            grouped[difficulty],
            key=lambda case: hashlib.sha256(f"{SEED}:{case['case_id']}".encode()).hexdigest(),
        )
        if len(ordered) != sum(quotas.values()):
            raise ValueError(f"{difficulty} quota expects {sum(quotas.values())}, got {len(ordered)}")
        cursor = 0
        for split in ("tune", "validation", "final"):
            for case in ordered[cursor:cursor + quotas[split]]:
                assignments[case["case_id"]] = split
            cursor += quotas[split]
    return assignments


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze the complete 50-case Web Evidence Gold v1 suite.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--resolution-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    cases = _load(args.dataset)
    resolution_rows = _load(args.resolution_index)
    assignments = assign_splits(cases, resolution_rows)
    outputs = {
        "tune": args.output_dir / "web_s3_gold_v1_tune_20.jsonl",
        "validation": args.output_dir / "web_s3_gold_v1_validation_15.jsonl",
        "final": args.output_dir / "web_s3_gold_v1_final_15.jsonl",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        split = assignments.get(case["case_id"])
        if not split:
            continue
        frozen = copy.deepcopy(case)
        frozen["split"] = split
        frozen["review_status"] = "frozen"
        rows_by_split[split].append(frozen)
    for split, path in outputs.items():
        with path.open("w", encoding="utf-8") as handle:
            for row in sorted(rows_by_split[split], key=lambda item: item["case_id"]):
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    frozen_ids = set(assignments)
    frozen_resolution_path = args.output_dir / "web_s3_gold_v1_resolution_index.jsonl"
    with frozen_resolution_path.open("w", encoding="utf-8") as handle:
        for row in sorted(
            (row for row in resolution_rows if row["case_id"] in frozen_ids),
            key=lambda item: (item["case_id"], item["atomic_id"]),
        ):
            frozen = dict(row)
            frozen["review_status"] = "frozen"
            handle.write(json.dumps(frozen, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "status": "frozen_web_gold_v1",
        "seed": SEED,
        "source_dataset_sha256": _sha(args.dataset),
        "source_resolution_index_sha256": _sha(args.resolution_index),
        "case_count": len(assignments),
        "atomic_question_count": sum(
            len(case["atomic_questions"]) for case in cases if case["case_id"] in frozen_ids
        ),
        "split_counts": {split: len(rows_by_split[split]) for split in outputs},
        "difficulty_counts": dict(sorted(Counter(
            case["difficulty"] for case in cases if case["case_id"] in frozen_ids
        ).items())),
        "files": {
            split: {"path": str(path), "sha256": _sha(path)} for split, path in outputs.items()
        },
        "resolution_index": {
            "path": str(frozen_resolution_path),
            "sha256": _sha(frozen_resolution_path),
        },
        "final_evaluated": False,
        "excluded_incomplete_case_count": len({case["case_id"] for case in cases} - frozen_ids),
        "same_family_reviewer_limitation": True,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
