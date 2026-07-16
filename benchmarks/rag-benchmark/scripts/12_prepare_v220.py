#!/usr/bin/env python3
"""Freeze v2.19 and prepare an independent double-review workspace for v2.20."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable


REVIEW_FIELDS = [
    "qid", "query_type", "query", "reference_answer",
    "current_relevant_chunks_json",
    "reviewer_a", "decision_a", "labels_a_json",
    "reviewer_b", "decision_b", "labels_b_json",
    "adjudicator", "adjudication", "final_relevant_chunks_json", "notes",
]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_rows(data: bytes) -> list[Dict[str, Any]]:
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    qids = [str(row.get("qid") or "") for row in rows]
    if not rows or any(not qid for qid in qids) or len(qids) != len(set(qids)):
        raise ValueError("source queries must contain unique non-empty qids")
    return rows


def _working_rows(rows: Iterable[Dict[str, Any]]) -> list[Dict[str, Any]]:
    prepared = []
    for source in rows:
        row = json.loads(json.dumps(source, ensure_ascii=False))
        row["reviewed"] = False
        metadata = dict(row.get("metadata") or {})
        for field in (
            "human_reviewer", "human_notes", "human_decision",
            "human_label_agreement", "reviewer_a", "reviewer_b", "adjudicator",
        ):
            metadata.pop(field, None)
        metadata["benchmark_version"] = "v2.20"
        metadata["review_status"] = "pending_double_review"
        metadata["source_benchmark_version"] = "v2.19"
        row["metadata"] = metadata
        prepared.append(row)
    return prepared


def prepare_v220(source: Path, output_dir: Path) -> Dict[str, Any]:
    source_data = source.read_bytes()
    source_hash = _sha256(source_data)
    rows = _load_rows(source_data)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("source_sha256") != source_hash:
            raise ValueError("v2.20 already exists for a different v2.19 source hash")
        return manifest

    frozen_path = output_dir / "source_queries_v2_19.jsonl"
    working_path = output_dir / "queries.jsonl"
    review_path = output_dir / "double_review.csv"
    frozen_path.write_bytes(source_data)

    working = _working_rows(rows)
    working_data = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in working
    ).encode("utf-8")
    working_path.write_bytes(working_data)

    with review_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "qid": row["qid"],
                "query_type": row.get("query_type", ""),
                "query": row.get("query", ""),
                "reference_answer": row.get("reference_answer", ""),
                "current_relevant_chunks_json": json.dumps(
                    row.get("relevant_chunks") or {}, ensure_ascii=False, sort_keys=True
                ),
                "reviewer_a": "", "decision_a": "", "labels_a_json": "",
                "reviewer_b": "", "decision_b": "", "labels_b_json": "",
                "adjudicator": "", "adjudication": "",
                "final_relevant_chunks_json": "", "notes": "",
            })

    manifest = {
        "schema_version": 1,
        "benchmark_version": "v2.20",
        "source_benchmark_version": "v2.19",
        "source_path": str(source.resolve()),
        "source_sha256": source_hash,
        "frozen_copy_sha256": _sha256(frozen_path.read_bytes()),
        "working_queries_sha256": _sha256(working_data),
        "query_count": len(rows),
        "review_status": "pending_double_review",
        "required_reviewers_per_query": 2,
        "final_split_seed": "rag-v220-adjudicated",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/golden_queries/v2/queries.jsonl")
    parser.add_argument("--output-dir", default="data/golden_queries/v2_20")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    source = Path(args.source)
    output = Path(args.output_dir)
    manifest = prepare_v220(
        source if source.is_absolute() else root / source,
        output if output.is_absolute() else root / output,
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
