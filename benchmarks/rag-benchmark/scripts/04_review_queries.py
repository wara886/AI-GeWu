#!/usr/bin/env python3
"""Export/import a stratified human review queue for Golden Queries."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_policy import get_policy, resolve_project_path
from benchmark_data import load_golden_queries, write_jsonl


def _review_selection(queries: list, minimum: int = 10) -> set:
    selected = {
        query["qid"]
        for query in queries
        if query.get("metadata", {}).get("ambiguous")
    }
    groups = defaultdict(list)
    for query in queries:
        groups[query["query_type"]].append(query)
    order = ["factual", "procedural", "comparative", "troubleshooting"]
    cursor = 0
    while len(selected) < minimum:
        group = groups[order[cursor % len(order)]]
        candidate = group[(cursor // len(order)) % len(group)]
        selected.add(candidate["qid"])
        cursor += 1
    return selected


def export_review(queries_path: Path, csv_path: Path) -> None:
    queries = load_golden_queries(queries_path)
    selected = _review_selection(queries)
    fields = [
        "qid",
        "query_type",
        "query",
        "reference_answer",
        "relevant_chunks_json",
        "decision",
        "reviewer",
        "notes",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for query in queries:
            if query["qid"] not in selected:
                continue
            writer.writerow(
                {
                    "qid": query["qid"],
                    "query_type": query["query_type"],
                    "query": query["query"],
                    "reference_answer": query["reference_answer"],
                    "relevant_chunks_json": json.dumps(
                        query["relevant_chunks"], ensure_ascii=False
                    ),
                    "decision": "",
                    "reviewer": "",
                    "notes": "",
                }
            )
    print(f"Exported {len(selected)} queries to {csv_path}")
    print("Set decision to accept or change; edit answer/labels for change rows.")


def import_review(queries_path: Path, csv_path: Path) -> None:
    queries = load_golden_queries(queries_path)
    by_id = {query["qid"]: query for query in queries}
    reviewed = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            decision = row.get("decision", "").strip().lower()
            if decision not in {"accept", "change"}:
                continue
            query = by_id.get(row["qid"])
            if query is None:
                raise ValueError(f"unknown qid in review CSV: {row['qid']}")
            if decision == "change":
                relevant = json.loads(row["relevant_chunks_json"])
                if not relevant:
                    raise ValueError(f"{row['qid']}: changed labels cannot be empty")
                query["relevant_chunks"] = {
                    str(chunk_id): int(score)
                    for chunk_id, score in relevant.items()
                    if int(score) > 0
                }
                query["reference_answer"] = row["reference_answer"].strip()
            query["reviewed"] = True
            query["metadata"]["human_reviewer"] = row.get("reviewer", "").strip()
            query["metadata"]["human_notes"] = row.get("notes", "").strip()
            query["metadata"]["human_decision"] = decision
            query["metadata"]["human_label_agreement"] = 1.0 if decision == "accept" else 0.0
            reviewed += 1
    write_jsonl(queries_path, [by_id[query["qid"]] for query in queries])
    print(f"Imported {reviewed} reviewed rows into {queries_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", action="store_true")
    action.add_argument("--import", dest="import_", action="store_true")
    parser.add_argument("--benchmark-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--queries")
    parser.add_argument("--csv")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    policy = get_policy(args.benchmark_version)
    queries_path = resolve_project_path(root, args.queries or policy.default_queries)
    csv_path = resolve_project_path(root, args.csv or policy.default_review_csv)
    if args.export:
        queries = load_golden_queries(queries_path)
        selected = _review_selection(queries, minimum=policy.min_reviewed)
        fields = [
            "qid",
            "query_type",
            "query",
            "reference_answer",
            "relevant_chunks_json",
            "decision",
            "reviewer",
            "notes",
        ]
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for query in queries:
                if query["qid"] not in selected:
                    continue
                writer.writerow(
                    {
                        "qid": query["qid"],
                        "query_type": query["query_type"],
                        "query": query["query"],
                        "reference_answer": query["reference_answer"],
                        "relevant_chunks_json": json.dumps(
                            query["relevant_chunks"], ensure_ascii=False
                        ),
                        "decision": "",
                        "reviewer": "",
                        "notes": "",
                    }
                )
        print(f"Exported {len(selected)} queries to {csv_path}")
        print("Set decision to accept or change; edit answer/labels for change rows.")
    else:
        import_review(queries_path, csv_path)


if __name__ == "__main__":
    main()
