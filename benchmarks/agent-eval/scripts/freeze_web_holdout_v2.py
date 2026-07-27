#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SEED = "web-s4-holdout-v2-20260725"
TARGET_COUNT = 15
DIFFICULTY_QUOTAS = {"easy": 3, "medium": 7, "hard": 5}
COVERAGE_MINIMUMS = {
    "official_docs": 3,
    "dynamic_fact": 4,
    "research_optics": 2,
    "culture_sports": 2,
    "price_policy_public_record": 2,
    "must_abstain": 2,
}


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _single_identity(rows: list[dict[str, Any]], fields: tuple[str, str], label: str) -> dict[str, str]:
    identities = {(str(row.get(fields[0]) or ""), str(row.get(fields[1]) or "")) for row in rows}
    if len(identities) != 1 or any(not value for value in next(iter(identities))):
        raise ValueError(f"{label} must contain exactly one non-empty identity")
    identity = next(iter(identities))
    return {fields[0]: identity[0], fields[1]: identity[1]}


def _coverage(cases: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for case in cases:
        counts.update(set(case.get("tags", [])) & set(COVERAGE_MINIMUMS))
    return counts


def _valid_selection(cases: list[dict[str, Any]]) -> bool:
    difficulties = Counter(case["difficulty"] for case in cases)
    coverage = _coverage(cases)
    return (
        len(cases) == TARGET_COUNT
        and difficulties == Counter(DIFFICULTY_QUOTAS)
        and all(coverage[tag] >= minimum for tag, minimum in COVERAGE_MINIMUMS.items())
    )


def select_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("duplicate case_id")
    ordered = sorted(
        cases,
        key=lambda case: hashlib.sha256(f"{SEED}:{case['case_id']}".encode()).hexdigest(),
    )
    suffix_difficulty: list[Counter[str]] = [Counter() for _ in range(len(ordered) + 1)]
    suffix_coverage: list[Counter[str]] = [Counter() for _ in range(len(ordered) + 1)]
    for index in range(len(ordered) - 1, -1, -1):
        suffix_difficulty[index] = suffix_difficulty[index + 1].copy()
        suffix_difficulty[index].update([ordered[index]["difficulty"]])
        suffix_coverage[index] = suffix_coverage[index + 1].copy()
        suffix_coverage[index].update(set(ordered[index].get("tags", [])) & set(COVERAGE_MINIMUMS))

    def search(index: int, selected: list[dict[str, Any]], difficulty: Counter[str], coverage: Counter[str]):
        if len(selected) == TARGET_COUNT:
            return list(selected) if _valid_selection(selected) else None
        if index == len(ordered) or len(selected) + len(ordered) - index < TARGET_COUNT:
            return None
        for name, quota in DIFFICULTY_QUOTAS.items():
            if difficulty[name] > quota or difficulty[name] + suffix_difficulty[index][name] < quota:
                return None
        for tag, minimum in COVERAGE_MINIMUMS.items():
            if coverage[tag] + suffix_coverage[index][tag] < minimum:
                return None

        case = ordered[index]
        case_difficulty = case["difficulty"]
        if difficulty[case_difficulty] < DIFFICULTY_QUOTAS[case_difficulty]:
            selected.append(case)
            difficulty.update([case_difficulty])
            tags = set(case.get("tags", [])) & set(COVERAGE_MINIMUMS)
            coverage.update(tags)
            result = search(index + 1, selected, difficulty, coverage)
            if result is not None:
                return result
            selected.pop()
            difficulty.subtract([case_difficulty])
            coverage.subtract(tags)
        return search(index + 1, selected, difficulty, coverage)

    selected = search(0, [], Counter(), Counter())
    if selected is None:
        raise ValueError("eligible pool cannot satisfy the pre-frozen difficulty and coverage quotas")
    return sorted(selected, key=lambda case: case["case_id"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze Web Holdout v2 as validation-only data.")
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
    candidate_rows = _load(args.candidate)
    reviewer_a_rows = _load(args.review_a)
    reviewer_b_rows = _load(args.review_b)
    reviewer_c_rows = _load(args.review_c)
    resolutions = {row["case_id"]: row for row in _load(args.resolution)}
    eligible = [case for case in dataset if resolutions.get(case["case_id"], {}).get("eligible_for_freeze")]
    selected = select_cases(eligible)
    frozen = []
    for case in selected:
        row = copy.deepcopy(case)
        row["split"] = "validation"
        row["review_status"] = "frozen"
        frozen.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in frozen:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "status": "frozen_web_holdout_v2_validation_only",
        "seed": SEED,
        "case_count": len(frozen),
        "atomic_question_count": sum(len(case["atomic_questions"]) for case in frozen),
        "difficulty_counts": dict(sorted(Counter(case["difficulty"] for case in frozen).items())),
        "coverage_counts": dict(sorted(_coverage(frozen).items())),
        "difficulty_quotas": DIFFICULTY_QUOTAS,
        "coverage_minimums": COVERAGE_MINIMUMS,
        "selected_case_ids": [case["case_id"] for case in frozen],
        "provenance": {
            "generator": _single_identity(
                [row["provenance"] for row in candidate_rows], ("generator", "model"), "candidate generator"
            ),
            "reviewer_a": _single_identity(reviewer_a_rows, ("reviewer_id", "reviewer_model"), "reviewer A"),
            "reviewer_b": _single_identity(reviewer_b_rows, ("reviewer_id", "reviewer_model"), "reviewer B"),
            "reviewer_c": _single_identity(reviewer_c_rows, ("reviewer_id", "reviewer_model"), "reviewer C"),
        },
        "files": {"validation": {"path": str(args.output), "sha256": _sha(args.output)}},
        "source_sha256": {
            "candidate": _sha(args.candidate),
            "adjudicated_dataset": _sha(args.dataset),
            "resolution": _sha(args.resolution),
            "novelty_report": _sha(args.novelty_report),
            "reviewer_a": _sha(args.review_a),
            "reviewer_b": _sha(args.review_b),
            "reviewer_c": _sha(args.review_c),
        },
        "same_family_reviewer_limitation": True,
        "product_chain_executed": False,
        "final_split_executed": False,
        "tune_split_created": False,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
