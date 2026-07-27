#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _percentile(values: list[int], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    searched = [row for row in rows if row["capture_status"] not in {"skipped_policy", "pending_dependency"}]
    successful = [row for row in searched if row["capture_status"] == "success"]
    policy_pass = [row for row in searched if row["policy_precheck"] == "pass"]
    policy_fail = [row for row in searched if row["policy_precheck"] == "fail"]
    all_domains: Counter[str] = Counter()
    nonpreferred_domains: Counter[str] = Counter()
    for row in searched:
        for source in row["sources"]:
            all_domains.update([source["domain"]])
            if not source["preferred_domain_match"]:
                nonpreferred_domains.update([source["domain"]])
    durations = [int(row["duration_ms"]) for row in searched]
    return {
        "status": "baseline_only_not_gold",
        "snapshot_count": len(rows),
        "searched_snapshot_count": len(searched),
        "skipped_policy_count": sum(row["capture_status"] == "skipped_policy" for row in rows),
        "pending_dependency_count": sum(row["capture_status"] == "pending_dependency" for row in rows),
        "search_success_count": len(successful),
        "search_success_rate": round(len(successful) / len(searched), 6) if searched else 0.0,
        "policy_precheck_pass_count": len(policy_pass),
        "policy_precheck_pass_rate": round(len(policy_pass) / len(searched), 6) if searched else 0.0,
        "policy_precheck_fail_count": len(policy_fail),
        "provider_request_count": sum(int(row["request_count"]) for row in searched),
        "source_count": sum(len(row["sources"]) for row in rows),
        "preferred_source_count": sum(int(row["preferred_source_count"]) for row in rows),
        "latency_ms": {
            "p50": _percentile(durations, 0.50),
            "p95": _percentile(durations, 0.95),
            "max": max(durations, default=0),
            "sum": sum(durations),
        },
        "insufficient_snapshot_ids": [
            row["snapshot_id"] for row in searched if row["capture_status"] == "insufficient"
        ],
        "policy_fail_snapshot_ids": [row["snapshot_id"] for row in policy_fail],
        "top_source_domains": dict(all_domains.most_common(20)),
        "top_nonpreferred_domains": dict(nonpreferred_domains.most_common(20)),
        "gate": {
            "http_success_is_not_gold": True,
            "requires_targeted_authority_retry": bool(policy_fail),
            "requires_source_semantic_review": True,
            "can_freeze_validation_or_final": False,
            "reason": "Evidence labels are unreviewed and authority-policy coverage is below 100%.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze deterministic gaps in unreviewed Web Evidence snapshots.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(_load(args.snapshot))
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
