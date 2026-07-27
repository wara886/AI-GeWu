#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


CORE_FIELDS = ("topic_relevance", "selection_role")


def _load(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["paper_id"]] = row
    return rows


def build_packet(candidate_path: Path, a_path: Path, b_path: Path) -> list[dict[str, Any]]:
    candidates = _load(candidate_path)
    reviewer_a = _load(a_path)
    reviewer_b = _load(b_path)
    if set(candidates) != set(reviewer_a) or set(candidates) != set(reviewer_b):
        raise ValueError("candidate and reviewer paper_id sets must match")
    packet = []
    for paper_id in sorted(candidates):
        left = reviewer_a[paper_id]
        right = reviewer_b[paper_id]
        differing = [field for field in CORE_FIELDS if left[field] != right[field]]
        if not differing:
            continue
        packet.append({
            "paper_id": paper_id,
            "differing_fields": differing,
            "candidate": candidates[paper_id],
            "reviewer_a": left,
            "reviewer_b": right,
        })
    return packet


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the core-label Paper Selection Reviewer C packet.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--reviewer-a", type=Path, required=True)
    parser.add_argument("--reviewer-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    packet = build_packet(args.candidates, args.reviewer_a, args.reviewer_b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in packet:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    field_counts = {field: sum(field in row["differing_fields"] for row in packet) for field in CORE_FIELDS}
    report = {
        "status": "ok",
        "review_count": len(packet),
        "field_disagreement_counts": field_counts,
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
