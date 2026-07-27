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


def merge_batches(batch_paths: list[Path], plan_path: Path, output_path: Path, manifest_path: Path) -> dict[str, Any]:
    expected_ids = {row["snapshot_id"] for row in _load(plan_path)}
    merged_by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids = []
    for path in batch_paths:
        for row in _load(path):
            snapshot_id = row["snapshot_id"]
            if snapshot_id in merged_by_id:
                duplicate_ids.append(snapshot_id)
                continue
            normalized = dict(row)
            normalized["sources"] = list(row["sources"][:8])
            normalized["preferred_source_count"] = sum(
                bool(source["preferred_domain_match"]) for source in normalized["sources"]
            )
            normalized["policy_precheck"] = (
                "pass" if normalized["preferred_source_count"] >= normalized["required_min_sources"] else "fail"
            )
            merged_by_id[snapshot_id] = normalized
    actual_ids = set(merged_by_id)
    missing = sorted(expected_ids - actual_ids)
    unexpected = sorted(actual_ids - expected_ids)
    if duplicate_ids or missing or unexpected:
        raise ValueError(json.dumps({
            "duplicate_snapshot_ids": sorted(set(duplicate_ids)),
            "missing_snapshot_ids": missing,
            "unexpected_snapshot_ids": unexpected,
        }, ensure_ascii=False, sort_keys=True))
    rows = [merged_by_id[snapshot_id] for snapshot_id in sorted(merged_by_id)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    status_counts = Counter(row["capture_status"] for row in rows)
    policy_counts = Counter(row["policy_precheck"] for row in rows)
    report = {
        "status": "semantic_targeted_retry_merged_unreviewed",
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "input_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in batch_paths
        },
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "snapshot_count": len(rows),
        "source_count": sum(len(row["sources"]) for row in rows),
        "request_count": sum(int(row["request_count"]) for row in rows),
        "capture_status_counts": dict(sorted(status_counts.items())),
        "policy_precheck_counts": dict(sorted(policy_counts.items())),
        "evidence_reviewed": False,
        "validation_or_final_created": False,
        "monetary_cost_status": "unknown_search_price_not_configured",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge disjoint Web targeted-retry batches.")
    parser.add_argument("--batch", type=Path, action="append", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    report = merge_batches(args.batch, args.plan, args.output, args.manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
