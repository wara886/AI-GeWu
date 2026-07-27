#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


LABELS = ("accept", "revise", "abstain")


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _cohen_kappa(a: list[str], b: list[str]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    observed = sum(left == right for left, right in zip(a, b)) / len(a)
    counts_a = Counter(a)
    counts_b = Counter(b)
    expected = sum((counts_a[label] / len(a)) * (counts_b[label] / len(b)) for label in LABELS)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def compare_reviews(path_a: Path, path_b: Path) -> dict[str, Any]:
    rows_a = _load(path_a)
    rows_b = _load(path_b)
    by_a = {row["case_id"]: row for row in rows_a}
    by_b = {row["case_id"]: row for row in rows_b}
    ids = sorted(set(by_a) | set(by_b))
    missing_a = sorted(set(by_b) - set(by_a))
    missing_b = sorted(set(by_a) - set(by_b))
    decisions_a: list[str] = []
    decisions_b: list[str] = []
    disagreements = []
    both_revise = []
    for case_id in ids:
        if case_id not in by_a or case_id not in by_b:
            continue
        left = by_a[case_id]
        right = by_b[case_id]
        decisions_a.append(left["decision"])
        decisions_b.append(right["decision"])
        if left["decision"] != right["decision"]:
            disagreements.append({
                "case_id": case_id,
                "reviewer_a": left["decision"],
                "reviewer_b": right["decision"],
                "reviewer_a_issues": left["issue_codes"],
                "reviewer_b_issues": right["issue_codes"],
            })
        elif left["decision"] == "revise":
            both_revise.append(case_id)
    return {
        "status": "ok" if not missing_a and not missing_b else "error",
        "case_count": len(decisions_a),
        "decision_agreement_count": sum(a == b for a, b in zip(decisions_a, decisions_b)),
        "decision_agreement_rate": round(sum(a == b for a, b in zip(decisions_a, decisions_b)) / len(decisions_a), 6),
        "cohen_kappa": round(_cohen_kappa(decisions_a, decisions_b), 6),
        "reviewer_a_counts": dict(sorted(Counter(decisions_a).items())),
        "reviewer_b_counts": dict(sorted(Counter(decisions_b).items())),
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "both_revise": both_revise,
        "missing_from_a": missing_a,
        "missing_from_b": missing_b,
        "adjudication_rule": "union_revisions; any revise keeps the candidate out of frozen splits until patched",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two blind Web Evidence reviews.")
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_reviews(args.review_a, args.review_b)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
