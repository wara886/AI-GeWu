#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["paper_id"]] = row
    return rows


def cohen_kappa(left: list[str], right: list[str]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(left_counts[key] / len(left) * right_counts[key] / len(right) for key in set(left_counts) | set(right_counts))
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def compare(a_path: Path, b_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    a_rows = _load(a_path)
    b_rows = _load(b_path)
    ids = sorted(set(a_rows) | set(b_rows))
    disagreements: list[dict[str, Any]] = []
    fields = ("decision", "topic_relevance", "selection_role")
    agreement_counts = Counter()
    for paper_id in ids:
        left = a_rows.get(paper_id)
        right = b_rows.get(paper_id)
        if left is None or right is None:
            disagreements.append({"paper_id": paper_id, "fields": ["missing_review"], "reviewer_a": left, "reviewer_b": right})
            continue
        differing = [field for field in fields if left[field] != right[field]]
        if sorted(left["exclusion_reasons"]) != sorted(right["exclusion_reasons"]):
            differing.append("exclusion_reasons")
        for field in fields:
            agreement_counts[field] += int(left[field] == right[field])
        if differing:
            disagreements.append({"paper_id": paper_id, "fields": differing, "reviewer_a": left, "reviewer_b": right})
    common = sorted(set(a_rows) & set(b_rows))
    report = {
        "status": "ok" if len(a_rows) == len(b_rows) == len(common) else "error",
        "review_count": len(common),
        "full_agreement_count": len(common) - len(disagreements),
        "disagreement_count": len(disagreements),
        "agreement_rates": {field: agreement_counts[field] / len(common) if common else 0.0 for field in fields},
        "kappa": {
            field: cohen_kappa([a_rows[paper_id][field] for paper_id in common], [b_rows[paper_id][field] for paper_id in common])
            for field in fields
        },
        "reviewer_a_counts": {field: dict(sorted(Counter(a_rows[paper_id][field] for paper_id in common).items())) for field in fields},
        "reviewer_b_counts": {field: dict(sorted(Counter(b_rows[paper_id][field] for paper_id in common).items())) for field in fields},
    }
    return report, disagreements


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare isolated Paper Selection reviews.")
    parser.add_argument("--reviewer-a", type=Path, required=True)
    parser.add_argument("--reviewer-b", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--disagreements", type=Path, required=True)
    args = parser.parse_args()
    report, disagreements = compare(args.reviewer_a, args.reviewer_b)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.disagreements.parent.mkdir(parents=True, exist_ok=True)
    with args.disagreements.open("w", encoding="utf-8") as handle:
        for row in disagreements:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
