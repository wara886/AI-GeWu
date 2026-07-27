#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DECISION_LABELS = (
    "accept", "retry_targeted", "expected_gap", "pending_dependency",
    "skipped_policy", "revise_policy", "abstain",
)
EVIDENCE_LABELS = ("supports", "refutes", "context_only", "irrelevant")


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _kappa(left: list[str], right: list[str], labels: tuple[str, ...]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    counts_left = Counter(left)
    counts_right = Counter(right)
    expected = sum((counts_left[label] / len(left)) * (counts_right[label] / len(right)) for label in labels)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def compare(path_a: Path, path_b: Path) -> dict[str, Any]:
    rows_a = _load(path_a)
    rows_b = _load(path_b)
    by_a = {row["snapshot_id"]: row for row in rows_a}
    by_b = {row["snapshot_id"]: row for row in rows_b}
    ids = sorted(set(by_a) | set(by_b))
    decisions_a = []
    decisions_b = []
    labels_a = []
    labels_b = []
    disagreements = []
    accepted_url_disagreements = []
    for snapshot_id in ids:
        if snapshot_id not in by_a or snapshot_id not in by_b:
            continue
        left = by_a[snapshot_id]
        right = by_b[snapshot_id]
        decisions_a.append(left["decision"])
        decisions_b.append(right["decision"])
        if left["decision"] != right["decision"]:
            disagreements.append({
                "snapshot_id": snapshot_id,
                "reviewer_a": left["decision"],
                "reviewer_b": right["decision"],
            })
        urls = sorted(set(left["evidence_labels"]) | set(right["evidence_labels"]))
        for url in urls:
            labels_a.append(left["evidence_labels"].get(url, "irrelevant"))
            labels_b.append(right["evidence_labels"].get(url, "irrelevant"))
        if set(left["accepted_source_urls"]) != set(right["accepted_source_urls"]):
            accepted_url_disagreements.append({
                "snapshot_id": snapshot_id,
                "reviewer_a_urls": left["accepted_source_urls"],
                "reviewer_b_urls": right["accepted_source_urls"],
            })
    decision_agreements = sum(a == b for a, b in zip(decisions_a, decisions_b))
    label_agreements = sum(a == b for a, b in zip(labels_a, labels_b))
    return {
        "status": "ok" if set(by_a) == set(by_b) else "error",
        "snapshot_count": len(decisions_a),
        "decision_agreement_count": decision_agreements,
        "decision_agreement_rate": round(decision_agreements / len(decisions_a), 6),
        "decision_cohen_kappa": round(_kappa(decisions_a, decisions_b, DECISION_LABELS), 6),
        "source_label_count": len(labels_a),
        "source_label_agreement_count": label_agreements,
        "source_label_agreement_rate": round(label_agreements / len(labels_a), 6) if labels_a else 1.0,
        "source_label_cohen_kappa": round(_kappa(labels_a, labels_b, EVIDENCE_LABELS), 6) if labels_a else 1.0,
        "reviewer_a_counts": dict(sorted(Counter(decisions_a).items())),
        "reviewer_b_counts": dict(sorted(Counter(decisions_b).items())),
        "decision_disagreement_count": len(disagreements),
        "decision_disagreements": disagreements,
        "accepted_url_disagreement_count": len(accepted_url_disagreements),
        "accepted_url_disagreements": accepted_url_disagreements,
        "adjudication_rule": (
            "Only dual-accept snapshots with enough shared accepted URLs may pass. "
            "Any retry_targeted, label conflict below source minimum, or semantic disagreement stays out of Gold."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two isolated Web Snapshot semantic reviews.")
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.review_a, args.review_b)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
