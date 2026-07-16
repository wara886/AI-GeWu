#!/usr/bin/env python3
"""Build a read-only evidence packet for v2.20 human qrel double review."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark_data import load_chunks  # noqa: E402


def build_review_evidence(
    queries: Iterable[Dict[str, Any]],
    chunks_by_id: Dict[str, Dict[str, Any]],
    *,
    excerpt_chars: int = 700,
) -> list[Dict[str, Any]]:
    packet = []
    for query in queries:
        labels = []
        missing = []
        doc_ids = set()
        domains = set()
        source_paths = set()
        for chunk_id, grade in (query.get("relevant_chunks") or {}).items():
            if float(grade or 0) <= 0:
                continue
            chunk = chunks_by_id.get(str(chunk_id))
            if chunk is None:
                missing.append(str(chunk_id))
                continue
            doc_ids.add(str(chunk.get("doc_id") or ""))
            domains.add(str(chunk.get("domain") or ""))
            source_paths.add(str(chunk.get("source_path") or ""))
            labels.append({
                "chunk_id": str(chunk_id),
                "grade": float(grade),
                "doc_id": str(chunk.get("doc_id") or ""),
                "domain": str(chunk.get("domain") or ""),
                "title": str(chunk.get("title") or ""),
                "source_path": str(chunk.get("source_path") or ""),
                "source_url": str(chunk.get("source_url") or ""),
                "excerpt": str(chunk.get("text") or "")[: max(1, int(excerpt_chars))],
            })
        flags = []
        if len(labels) > 10:
            flags.append("top10_capacity_limited")
        if len(doc_ids) >= 5:
            flags.append("broad_document_spread")
        if len(domains) >= 3:
            flags.append("cross_domain_labels")
        if missing:
            flags.append("missing_chunk_ids")
        packet.append({
            "qid": str(query.get("qid") or ""),
            "query": str(query.get("query") or ""),
            "query_type": str(query.get("query_type") or ""),
            "reference_answer": str(query.get("reference_answer") or ""),
            "reviewed": bool(query.get("reviewed")),
            "review_status": str((query.get("metadata") or {}).get("review_status") or ""),
            "flags": flags,
            "relevant_count": len(labels),
            "document_count": len(doc_ids),
            "domain_count": len(domains),
            "source_path_count": len(source_paths),
            "missing_chunk_ids": missing,
            "current_labels": labels,
        })
    return packet


def summarize_review_evidence(packet: list[Dict[str, Any]]) -> Dict[str, Any]:
    label_counts = [int(row["relevant_count"]) for row in packet]
    return {
        "schema_version": 1,
        "query_count": len(packet),
        "reviewed_count": sum(bool(row["reviewed"]) for row in packet),
        "current_label_count": sum(label_counts),
        "mean_labels_per_query": statistics.mean(label_counts) if label_counts else 0.0,
        "max_labels_per_query": max(label_counts, default=0),
        "flag_counts": {
            flag: sum(flag in row["flags"] for row in packet)
            for flag in (
                "top10_capacity_limited",
                "broad_document_spread",
                "cross_domain_labels",
                "missing_chunk_ids",
            )
        },
        "review_policy": "two independent human reviewers; adjudicate disagreements; do not auto-accept flags",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default="data/golden_queries/v2_20/queries.jsonl")
    parser.add_argument("--chunks", default="data/chunks/chunks.jsonl")
    parser.add_argument("--output", default="results/review/v2_20/review_evidence.jsonl")
    parser.add_argument("--summary", default="results/review/v2_20/review_summary.json")
    parser.add_argument("--excerpt-chars", type=int, default=700)
    args = parser.parse_args()

    query_path = Path(args.queries)
    chunk_path = Path(args.chunks)
    output_path = Path(args.output)
    summary_path = Path(args.summary)
    query_path = query_path if query_path.is_absolute() else ROOT / query_path
    chunk_path = chunk_path if chunk_path.is_absolute() else ROOT / chunk_path
    output_path = output_path if output_path.is_absolute() else ROOT / output_path
    summary_path = summary_path if summary_path.is_absolute() else ROOT / summary_path

    queries = [json.loads(line) for line in query_path.open(encoding="utf-8") if line.strip()]
    chunks = {str(row["chunk_id"]): row for row in load_chunks(chunk_path, formal=True)}
    packet = build_review_evidence(queries, chunks, excerpt_chars=args.excerpt_chars)
    summary = summarize_review_evidence(packet)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in packet:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**summary, "output": str(output_path), "summary": str(summary_path)}, ensure_ascii=False))
    return 0 if summary["flag_counts"]["missing_chunk_ids"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
