#!/usr/bin/env python3
"""Merge strict dual-accept consensus with a bounded third adjudication lane."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def finalize(
    candidates_path: Path,
    comparison_path: Path,
    adjudication_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = _load_jsonl(candidates_path)
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    adjudication = _load_jsonl(adjudication_path)
    candidate_ids = [str(item.get("answer_id") or "") for item in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate answer_id values must be unique")
    dual_accept = set(comparison.get("dual_accept_answer_ids") or [])
    adjudication_map = {str(item.get("answer_id") or ""): item for item in adjudication}
    if len(adjudication_map) != len(adjudication):
        raise ValueError("adjudication answer_id values must be unique")
    expected_adjudication = set(candidate_ids) - dual_accept
    if set(adjudication_map) != expected_adjudication:
        missing = sorted(expected_adjudication - set(adjudication_map))
        extra = sorted(set(adjudication_map) - expected_adjudication)
        raise ValueError(f"adjudication coverage mismatch: missing={missing}, extra={extra}")

    resolved: list[dict[str, Any]] = []
    for answer_id in candidate_ids:
        if answer_id in dual_accept:
            resolved.append({
                "answer_id": answer_id,
                "final_decision": "accept",
                "resolution_source": "strict_dual_accept",
                "atomic_reviews": [],
                "rationale": "Both isolated reviewers accepted with identical atomic evidence mappings.",
            })
            continue
        row = adjudication_map[answer_id]
        resolved.append({
            "answer_id": answer_id,
            "final_decision": str(row.get("decision") or ""),
            "resolution_source": "third_reviewer_adjudication",
            "atomic_reviews": list(row.get("atomic_reviews") or []),
            "rationale": str(row.get("rationale") or ""),
        })
    counts = Counter(item["final_decision"] for item in resolved)
    revision_ids = [item["answer_id"] for item in resolved if item["final_decision"] != "accept"]
    report = {
        "status": "pass" if not revision_ids else "needs_revision",
        "candidate_count": len(candidates),
        "strict_dual_accept_count": len(dual_accept),
        "adjudicated_count": len(adjudication),
        "final_decision_counts": dict(sorted(counts.items())),
        "revision_answer_ids": revision_ids,
        "freeze_allowed": not revision_ids,
        "candidate_sha256": hashlib.sha256(candidates_path.read_bytes()).hexdigest(),
        "comparison_sha256": hashlib.sha256(comparison_path.read_bytes()).hexdigest(),
        "adjudication_sha256": hashlib.sha256(adjudication_path.read_bytes()).hexdigest(),
        "final_split_executed": False,
    }
    return resolved, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Finalize Tune Web answer reviews after third adjudication.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    resolved, report = finalize(args.candidates, args.comparison, args.adjudication)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in resolved),
        encoding="utf-8",
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
