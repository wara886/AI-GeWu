#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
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


def _placeholder_dependency(row: dict[str, Any]) -> bool:
    query = str(row.get("search_query") or "").casefold()
    return query.startswith("selected ") and any(marker in query for marker in ("这两篇", "these papers"))


def merge(baseline_path: Path, retry_path: Path, output_path: Path, manifest_path: Path) -> dict[str, Any]:
    baseline = _load(baseline_path)
    retry = {row["snapshot_id"]: row for row in _load(retry_path)}
    selected_from: Counter[str] = Counter()
    merged = []
    for base in baseline:
        if _placeholder_dependency(base):
            row = copy.deepcopy(base)
            row.update({
                "capture_status": "pending_dependency",
                "backend": "none",
                "request_count": 0,
                "duration_ms": 0,
                "sources": [],
                "preferred_source_count": 0,
                "policy_precheck": "pending_review",
                "error": "Resolve the selected paper identities from the upstream atomic question before retrieval.",
            })
            selected_from.update(["pending_dependency"])
        else:
            authority = retry.get(base["snapshot_id"])
            if authority and authority["policy_precheck"] == "pass":
                row = copy.deepcopy(authority)
                selected_from.update(["authority_retry"])
            else:
                row = copy.deepcopy(base)
                selected_from.update(["baseline"])
        merged.append(row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    statuses = Counter(row["capture_status"] for row in merged)
    policies = Counter(row["policy_precheck"] for row in merged)
    manifest = {
        "status": "merged_unreviewed_not_gold",
        "baseline_sha256": _sha(baseline_path),
        "authority_retry_sha256": _sha(retry_path),
        "output_sha256": _sha(output_path),
        "snapshot_count": len(merged),
        "capture_status_counts": dict(sorted(statuses.items())),
        "policy_precheck_counts": dict(sorted(policies.items())),
        "selected_from_counts": dict(sorted(selected_from.items())),
        "evidence_reviewed": False,
        "validation_or_final_created": False,
        "known_limitations": [
            "Two ambiguous same-title music questions still require semantic review.",
            "Two paper follow-up questions are pending upstream paper identity resolution.",
            "Baseline request_count records logical provider operations; authority retry counts HTTP attempts.",
            "Search price is not configured, so no monetary cost claim is allowed.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge baseline and authority-retry Web snapshots without hiding failures.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--authority-retry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    report = merge(args.baseline, args.authority_retry, args.output, args.manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
