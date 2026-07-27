#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_index(
    baseline_snapshot_path: Path,
    initial_adjudication_path: Path,
    semantic_snapshot_path: Path,
    semantic_adjudication_path: Path,
    extract_snapshot_path: Path,
    extract_adjudication_path: Path,
    overrides: list[tuple[Path, Path]] | None = None,
) -> list[dict[str, Any]]:
    baseline = {row["snapshot_id"]: row for row in _load(baseline_snapshot_path)}
    initial = {row["snapshot_id"]: row for row in _load(initial_adjudication_path)}
    semantic_snapshots = {row["snapshot_id"]: row for row in _load(semantic_snapshot_path)}
    semantic = {row["snapshot_id"]: row for row in _load(semantic_adjudication_path)}
    extract_snapshots = {row["snapshot_id"]: row for row in _load(extract_snapshot_path)}
    extract = {row["snapshot_id"]: row for row in _load(extract_adjudication_path)}
    override_snapshots: dict[str, dict[str, Any]] = {}
    override_reviews: dict[str, dict[str, Any]] = {}
    for snapshot_path, review_path in overrides or []:
        override_snapshots.update({row["snapshot_id"]: row for row in _load(snapshot_path)})
        override_reviews.update({row["snapshot_id"]: row for row in _load(review_path)})
    rows = []
    for snapshot_id in sorted(baseline):
        base = baseline[snapshot_id]
        review = initial[snapshot_id]
        source = base
        source_stage = "baseline"
        final_review = review
        if review["decision"] == "retry_targeted":
            semantic_review = semantic.get(snapshot_id)
            if semantic_review and semantic_review["decision"] == "accept":
                source = semantic_snapshots[snapshot_id]
                source_stage = "semantic_search_retry"
                final_review = semantic_review
            else:
                extract_review = extract.get(snapshot_id)
                if extract_review and extract_review["decision"] == "accept":
                    source = extract_snapshots[snapshot_id]
                    source_stage = "extract_retry"
                    final_review = extract_review
                else:
                    source_stage = "unresolved"
                    final_review = extract_review or semantic_review or review
        override_review = override_reviews.get(snapshot_id)
        if override_review and override_review["decision"] == "accept":
            source = override_snapshots[snapshot_id]
            source_stage = "targeted_override_retry"
            final_review = override_review
        rows.append({
            "snapshot_id": snapshot_id,
            "case_id": base["case_id"],
            "atomic_id": base["atomic_id"],
            "final_decision": final_review["decision"],
            "evidence_stage": source_stage,
            "evidence_captured_at": source["captured_at"],
            "evidence_query_sha256": source["query_sha256"],
            "evidence_source_urls": list(final_review["accepted_source_urls"]),
            "required_min_sources": int(source["required_min_sources"]),
            "review_status": "adjudicated_not_frozen",
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the final unresolved-aware Web Evidence resolution index.")
    parser.add_argument("--baseline-snapshot", type=Path, required=True)
    parser.add_argument("--initial-adjudication", type=Path, required=True)
    parser.add_argument("--semantic-snapshot", type=Path, required=True)
    parser.add_argument("--semantic-adjudication", type=Path, required=True)
    parser.add_argument("--extract-snapshot", type=Path, required=True)
    parser.add_argument("--extract-adjudication", type=Path, required=True)
    parser.add_argument("--override-snapshot", type=Path, action="append", default=[])
    parser.add_argument("--override-adjudication", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if len(args.override_snapshot) != len(args.override_adjudication):
        parser.error("--override-snapshot and --override-adjudication counts must match")
    rows = build_index(
        args.baseline_snapshot, args.initial_adjudication,
        args.semantic_snapshot, args.semantic_adjudication,
        args.extract_snapshot, args.extract_adjudication,
        list(zip(args.override_snapshot, args.override_adjudication)),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    blocking = {"retry_targeted", "pending_dependency", "abstain", "revise_policy"}
    complete_case_ids = sorted(
        case_id for case_id, atomics in by_case.items()
        if all(row["final_decision"] not in blocking for row in atomics)
    )
    incomplete_case_ids = sorted(set(by_case) - set(complete_case_ids))
    decisions = Counter(row["final_decision"] for row in rows)
    stages = Counter(row["evidence_stage"] for row in rows)
    report = {
        "status": "resolution_index_not_frozen",
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "snapshot_count": len(rows),
        "case_count": len(by_case),
        "decision_counts": dict(sorted(decisions.items())),
        "evidence_stage_counts": dict(sorted(stages.items())),
        "complete_case_count": len(complete_case_ids),
        "incomplete_case_count": len(incomplete_case_ids),
        "complete_case_ids": complete_case_ids,
        "incomplete_case_ids": incomplete_case_ids,
        "can_freeze_full_candidate": not incomplete_case_ids,
        "validation_or_final_created": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
