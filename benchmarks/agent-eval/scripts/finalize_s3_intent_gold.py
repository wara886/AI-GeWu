#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List


LABEL_FIELDS = (
    "expected_count",
    "expected_routes",
    "expected_dependencies",
    "expected_constraints",
    "expected_intent_constraints",
    "expected_confirmation_ids",
    "expected_clarification",
)
SPLIT_CAPACITY_PER_CATEGORY = {"tune": 4, "validation": 3, "final": 3}
DIFFICULTY_CAPACITY_PER_CATEGORY = {"easy": 2, "medium": 5, "hard": 3}
SELECTION_SEED = "s3-intent-gold-v1-selection"
ASSIGNMENT_SEED = "s3-intent-gold-v1-assignment"
PINNED_TUNE_IDS = {"intent-s3a-090"}


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"gold_dependency_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_rank(seed: str, case_id: str) -> str:
    return hashlib.sha256(f"{seed}:{case_id}".encode("utf-8")).hexdigest()


def _review_labels(row: Dict[str, Any]) -> Dict[str, Any]:
    return {field: row["reviewed_labels"][field] for field in LABEL_FIELDS}


def build_adjudicated_cases(
    candidate_path: Path,
    review_a_path: Path,
    review_b_path: Path,
    disagreement_path: Path,
    deterministic_path: Path,
    reviewer_c_path: Path,
    guard_supplement_path: Path,
    validator_script: Path,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    validator = _load_module(validator_script)
    candidates = _read_jsonl(candidate_path)
    review_a = {row["case_id"]: row for row in _read_jsonl(review_a_path)}
    review_b = {row["case_id"]: row for row in _read_jsonl(review_b_path)}
    disagreement_ids = {row["case_id"] for row in _read_jsonl(disagreement_path)}
    deterministic = {row["case_id"]: row for row in _read_jsonl(deterministic_path)}
    reviewer_c_payload = json.loads(reviewer_c_path.read_text(encoding="utf-8"))
    reviewer_c = {row["case_id"]: row for row in reviewer_c_payload["reviews"]}
    guard_supplement = json.loads(guard_supplement_path.read_text(encoding="utf-8"))

    candidate_ids = {row["case_id"] for row in candidates}
    if set(review_a) != candidate_ids or set(review_b) != candidate_ids:
        raise ValueError("A/B reviews must cover all candidate IDs")
    if set(deterministic) & set(reviewer_c):
        raise ValueError("deterministic and Reviewer C resolution sets must be disjoint")
    if set(deterministic) | set(reviewer_c) != disagreement_ids:
        raise ValueError("resolution sets must cover every disagreement exactly once")
    if guard_supplement.get("case_id") != "intent-s3a-090" or guard_supplement.get("decision") != "resolve":
        raise ValueError("intent-s3a-090 requires a resolved Guard supplement")

    output = []
    method_counts = Counter()
    for candidate in candidates:
        case_id = candidate["case_id"]
        guards: List[Dict[str, Any]] = []
        if case_id not in disagreement_ids:
            labels_a = _review_labels(review_a[case_id])
            labels_b = _review_labels(review_b[case_id])
            if labels_a != labels_b:
                raise ValueError(f"agreed case has different labels: {case_id}")
            labels = labels_a
            method_counts["ab_agreement"] += 1
        elif case_id in deterministic:
            labels = deterministic[case_id]["resolved_labels"]
            method_counts["deterministic_scope_rule"] += 1
        else:
            review = reviewer_c[case_id]
            if review["decision"] == "abstain" and case_id != "intent-s3a-090":
                raise ValueError(f"unresolved Reviewer C abstention: {case_id}")
            labels = _review_labels(review)
            method_counts["isolated_reviewer_c"] += 1
            if case_id == "intent-s3a-090":
                guards = guard_supplement["expected_guards"]
                method_counts["guard_supplement"] += 1

        row = dict(candidate)
        row.update(labels)
        row["expected_guards"] = guards
        row["split"] = "candidate"
        row["review_status"] = "adjudicated"
        errors = validator.validate_case(row, "bare")
        if errors:
            raise ValueError(f"invalid adjudicated case {case_id}: {'; '.join(errors)}")
        output.append(row)

    if len(output) != 120 or method_counts != Counter({
        "ab_agreement": 97,
        "deterministic_scope_rule": 16,
        "isolated_reviewer_c": 7,
        "guard_supplement": 1,
    }):
        raise ValueError(f"unexpected adjudication coverage: {dict(method_counts)}")
    report = {
        "candidate_count": len(output),
        "method_counts": dict(sorted(method_counts.items())),
        "same_family_protocol_override": True,
        "heterogeneous_review_completed": False,
        "planner_was_run": False,
    }
    return output, report


def freeze_splits(
    adjudicated: List[Dict[str, Any]],
    validator_script: Path,
) -> tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    validator = _load_module(validator_script)
    by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in adjudicated:
        category = row["tags"][0]
        if category not in set("ABCDEFGHIJ"):
            raise ValueError(f"missing A-J category tag: {row['case_id']}")
        by_category[category].append(row)
    if set(by_category) != set("ABCDEFGHIJ") or any(len(rows) != 12 for rows in by_category.values()):
        raise ValueError("each A-J category must contain exactly 12 adjudicated candidates")

    selected: List[Dict[str, Any]] = []
    dropped_ids: List[str] = []
    for category in "ABCDEFGHIJ":
        category_selected = []
        for difficulty, capacity in DIFFICULTY_CAPACITY_PER_CATEGORY.items():
            rows = [row for row in by_category[category] if row["difficulty"] == difficulty]
            rows.sort(key=lambda row: _stable_rank(SELECTION_SEED, row["case_id"]))
            if len(rows) < capacity:
                raise ValueError(f"category {category} lacks {difficulty} coverage")
            category_selected.extend(rows[:capacity])
            dropped_ids.extend(row["case_id"] for row in rows[capacity:])
        if len(category_selected) != 10:
            raise ValueError(f"category {category} did not select exactly 10 cases")
        selected.extend(category_selected)

    split_rows: Dict[str, List[Dict[str, Any]]] = {name: [] for name in SPLIT_CAPACITY_PER_CATEGORY}
    for category in "ABCDEFGHIJ":
        rows = [row for row in selected if row["tags"][0] == category]
        rows.sort(key=lambda row: _stable_rank(ASSIGNMENT_SEED, row["case_id"]))
        pinned = [row for row in rows if row["case_id"] in PINNED_TUNE_IDS]
        rows = pinned + [row for row in rows if row["case_id"] not in PINNED_TUNE_IDS]
        cursor = 0
        for split, capacity in SPLIT_CAPACITY_PER_CATEGORY.items():
            for source_row in rows[cursor:cursor + capacity]:
                row = dict(source_row)
                row["split"] = split
                row["review_status"] = "frozen"
                row["source"] = "s3-intent-gold-v1-20260723"
                errors = validator.validate_case(row, "frozen")
                if errors:
                    raise ValueError(f"invalid frozen case {row['case_id']}: {'; '.join(errors)}")
                split_rows[split].append(row)
            cursor += capacity

    expected_counts = {"tune": 40, "validation": 30, "final": 30}
    actual_counts = {name: len(rows) for name, rows in split_rows.items()}
    if actual_counts != expected_counts or len(dropped_ids) != 20:
        raise ValueError(f"unexpected split counts: {actual_counts}; dropped={len(dropped_ids)}")
    return split_rows, sorted(dropped_ids)


def _coverage(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "count": len(rows),
        "category_counts": dict(sorted(Counter(row["tags"][0] for row in rows).items())),
        "difficulty_counts": dict(sorted(Counter(row["difficulty"] for row in rows).items())),
        "route_counts": dict(sorted(Counter(route for row in rows for route in row["expected_routes"]).items())),
        "safety_veto_count": sum("safety_veto_required" in row["tags"] for row in rows),
        "guard_count": sum(bool(row["expected_guards"]) for row in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Finalize adjudicated S3 intent labels and freeze Gold v1")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--disagreements", type=Path, required=True)
    parser.add_argument("--deterministic", type=Path, required=True)
    parser.add_argument("--reviewer-c", type=Path, required=True)
    parser.add_argument("--guard-supplement", type=Path, required=True)
    parser.add_argument("--adjudicated-output", type=Path, required=True)
    parser.add_argument("--tune-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    parser.add_argument("--final-output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument(
        "--validator",
        type=Path,
        default=Path(__file__).with_name("validate_intent_suite.py"),
    )
    args = parser.parse_args()

    adjudicated, adjudication_report = build_adjudicated_cases(
        args.candidate,
        args.review_a,
        args.review_b,
        args.disagreements,
        args.deterministic,
        args.reviewer_c,
        args.guard_supplement,
        args.validator,
    )
    split_rows, dropped_ids = freeze_splits(adjudicated, args.validator)
    _write_jsonl(args.adjudicated_output, adjudicated)
    _write_jsonl(args.tune_output, split_rows["tune"])
    _write_jsonl(args.validation_output, split_rows["validation"])
    _write_jsonl(args.final_output, split_rows["final"])

    manifest = {
        "schema_version": 1,
        "suite": "s3-intent-gold-v1",
        "status": "frozen",
        "protocol_override": "docs/s3_reviewer_c_protocol_override_20260723.md",
        "methodology_limitation": (
            "Reviewer A, Reviewer B and user-authorized isolated Reviewer C are all GPT/Codex family; "
            "context isolation was enforced, but heterogeneous-model review was not completed."
        ),
        "adjudication": adjudication_report,
        "selection": {
            "strategy": "A-J each select easy=2/medium=5/hard=3; assign tune=4/validation=3/final=3",
            "selection_seed": SELECTION_SEED,
            "assignment_seed": ASSIGNMENT_SEED,
            "pinned_tune_ids": sorted(PINNED_TUNE_IDS),
            "dropped_candidate_ids": dropped_ids,
        },
        "files": {
            "adjudicated_120": {"path": str(args.adjudicated_output), "sha256": _sha256(args.adjudicated_output)},
            "tune_40": {"path": str(args.tune_output), "sha256": _sha256(args.tune_output)},
            "validation_30": {"path": str(args.validation_output), "sha256": _sha256(args.validation_output)},
            "final_30": {"path": str(args.final_output), "sha256": _sha256(args.final_output)},
        },
        "coverage": {name: _coverage(rows) for name, rows in split_rows.items()},
        "final_sealed": True,
        "planner_was_run_during_adjudication": False,
    }
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
