#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adjudicate(snapshot_path: Path, path_a: Path, path_b: Path, output_path: Path, report_path: Path) -> dict[str, Any]:
    snapshots = _load(snapshot_path)
    by_a = {row["snapshot_id"]: row for row in _load(path_a)}
    by_b = {row["snapshot_id"]: row for row in _load(path_b)}
    adjudicated = []
    counts: Counter[str] = Counter()
    for snapshot in snapshots:
        snapshot_id = snapshot["snapshot_id"]
        left = by_a[snapshot_id]
        right = by_b[snapshot_id]
        source_urls = [source["url"] for source in snapshot["sources"]]
        shared_accepted = []
        shared_labels: dict[str, str] = {}
        for url in source_urls:
            left_label = left["evidence_labels"].get(url)
            right_label = right["evidence_labels"].get(url)
            if (
                url in left["accepted_source_urls"]
                and url in right["accepted_source_urls"]
                and left_label == right_label
                and left_label in {"supports", "refutes"}
            ):
                shared_accepted.append(url)
                shared_labels[url] = left_label
        status = snapshot["capture_status"]
        if status == "skipped_policy":
            decision = "skipped_policy"
        elif status == "pending_dependency":
            decision = "pending_dependency"
        elif left["decision"] == right["decision"] == "expected_gap":
            decision = "expected_gap"
        elif left["decision"] == right["decision"] == "accept" and len(shared_accepted) >= int(snapshot["required_min_sources"]):
            decision = "accept"
        else:
            decision = "retry_targeted"
        counts.update([decision])
        rejected = [url for url in source_urls if url not in shared_accepted]
        labels = {
            url: shared_labels.get(
                url,
                "irrelevant" if (
                    left["evidence_labels"].get(url) == "irrelevant"
                    and right["evidence_labels"].get(url) == "irrelevant"
                ) else "context_only",
            )
            for url in source_urls
        }
        adjudicated.append({
            "snapshot_id": snapshot_id,
            "reviewer_id": "deterministic-snapshot-adjudicator",
            "reviewer_model": "code",
            "decision": decision,
            "confidence": 1.0 if decision in {"skipped_policy", "pending_dependency"} else 0.9,
            "accepted_source_urls": shared_accepted,
            "rejected_source_urls": rejected,
            "evidence_labels": labels,
            "rationale": (
                "Deterministic conservative adjudication: dual accept and enough identically labeled shared sources are required; "
                "otherwise the snapshot remains outside Gold and requires targeted retry."
            ),
            "policy_revision": {},
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in adjudicated:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "status": "adjudicated_not_frozen",
        "snapshot_sha256": _sha(snapshot_path),
        "reviewer_a_sha256": _sha(path_a),
        "reviewer_b_sha256": _sha(path_b),
        "output_sha256": _sha(output_path),
        "snapshot_count": len(snapshots),
        "decision_counts": dict(sorted(counts.items())),
        "retry_snapshot_ids": [
            row["snapshot_id"] for row in adjudicated if row["decision"] == "retry_targeted"
        ],
        "reviewer_c_required": False,
        "reviewer_c_reason": "Conservative deterministic gate does not resolve semantic disagreements in favor of acceptance.",
        "can_freeze_validation_or_final": False,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Conservatively adjudicate two Web Snapshot semantic reviews.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = adjudicate(args.snapshot, args.review_a, args.review_b, args.output, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
