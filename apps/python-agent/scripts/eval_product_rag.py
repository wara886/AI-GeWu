#!/usr/bin/env python3
"""Evaluate the running product RAG API on golden queries."""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Set


def load_queries(path: Path, limit: int = 0) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def chunk_doc_id(chunk_id: str) -> str:
    parts = str(chunk_id or "").rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return str(chunk_id or "")


def call_rag(
    base_url: str,
    question: str,
    timeout_s: float,
    *,
    retrieve_only: bool,
    top_k: int,
    candidate_top_k: int,
) -> dict:
    payload = json.dumps(
        {
            "question": question,
            "retrieve_only": retrieve_only,
            "top_k": top_k,
            "candidate_top_k": max(0, int(candidate_top_k or 0)),
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/rag/query",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def normalize_results(payload: dict) -> List[dict]:
    rows = payload.get("results") or payload.get("sources") or []
    out = []
    seen = set()
    for rank, row in enumerate(rows, start=1):
        chunk_id = row.get("external_chunk_id") or row.get("chunk_id") or row.get("id")
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        out.append({
            "chunk_id": str(chunk_id),
            "doc_id": str(row.get("doc_id") or chunk_doc_id(chunk_id)),
            "rank": rank,
            "score": float(row.get("score", 0.0) or 0.0),
        })
    return out


def recall_at_k(relevant: Set[str], results: List[dict], k: int) -> float:
    if not relevant:
        return 0.0
    top_ids = {row["chunk_id"] for row in results[:k]}
    return len(relevant & top_ids) / len(relevant)


def hit_at_k(relevant: Set[str], results: List[dict], k: int) -> float:
    top_ids = {row["chunk_id"] for row in results[:k]}
    return 1.0 if relevant & top_ids else 0.0


def dcg(scores: Iterable[float], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(list(scores)[:k]):
        total += (2.0**float(rel) - 1.0) / math.log2(idx + 2)
    return total


def ndcg_at_k(graded: Dict[str, int], results: List[dict], k: int) -> float:
    if not graded:
        return 0.0
    retrieved = [float(graded.get(row["chunk_id"], 0.0)) for row in results[:k]]
    ideal = sorted((float(value) for value in graded.values()), reverse=True)[:k]
    denom = dcg(ideal, k)
    if denom <= 0:
        return 0.0
    return dcg(retrieved, k) / denom


def doc_recall_at_k(relevant_doc_ids: Set[str], results: List[dict], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    top_doc_ids = {row.get("doc_id") for row in results[:k]}
    return len(relevant_doc_ids & top_doc_ids) / len(relevant_doc_ids)


def doc_hit_at_k(relevant_doc_ids: Set[str], results: List[dict], k: int) -> float:
    top_doc_ids = {row.get("doc_id") for row in results[:k]}
    return 1.0 if relevant_doc_ids & top_doc_ids else 0.0


def mean(rows: List[dict], key: str) -> float:
    values = [float(row.get(key, 0.0) or 0.0) for row in rows]
    return sum(values) / len(values) if values else 0.0


def evaluate_one(query: dict, payload: dict, elapsed_ms: int) -> dict:
    relevant = {chunk_id for chunk_id, score in (query.get("relevant_chunks") or {}).items() if score > 0}
    graded = {
        chunk_id: int(score)
        for chunk_id, score in (query.get("relevant_chunks") or {}).items()
        if int(score or 0) > 0
    }
    relevant_doc_ids = {chunk_doc_id(chunk_id) for chunk_id in relevant}
    results = normalize_results(payload)
    metrics = {
        "qid": query.get("qid"),
        "query": query.get("query"),
        "elapsed_ms": elapsed_ms,
        "result_count": len(results),
        "recall@1": recall_at_k(relevant, results, 1),
        "recall@3": recall_at_k(relevant, results, 3),
        "recall@5": recall_at_k(relevant, results, 5),
        "recall@10": recall_at_k(relevant, results, 10),
        "hit_rate@1": hit_at_k(relevant, results, 1),
        "hit_rate@3": hit_at_k(relevant, results, 3),
        "hit_rate@5": hit_at_k(relevant, results, 5),
        "hit_rate@10": hit_at_k(relevant, results, 10),
        "ndcg@3": ndcg_at_k(graded, results, 3),
        "ndcg@5": ndcg_at_k(graded, results, 5),
        "ndcg@10": ndcg_at_k(graded, results, 10),
        "doc_recall@1": doc_recall_at_k(relevant_doc_ids, results, 1),
        "doc_recall@3": doc_recall_at_k(relevant_doc_ids, results, 3),
        "doc_recall@5": doc_recall_at_k(relevant_doc_ids, results, 5),
        "doc_recall@10": doc_recall_at_k(relevant_doc_ids, results, 10),
        "doc_hit_rate@1": doc_hit_at_k(relevant_doc_ids, results, 1),
        "doc_hit_rate@3": doc_hit_at_k(relevant_doc_ids, results, 3),
        "doc_hit_rate@5": doc_hit_at_k(relevant_doc_ids, results, 5),
        "doc_hit_rate@10": doc_hit_at_k(relevant_doc_ids, results, 10),
        "answer_preview": str(payload.get("answer") or "")[:240],
        "diagnostics": payload.get("diagnostics") or {},
        "top_chunk_ids": [row["chunk_id"] for row in results[:10]],
    }
    return metrics


def aggregate(per_query: List[dict]) -> dict:
    keys = [
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "hit_rate@1",
        "hit_rate@3",
        "hit_rate@5",
        "hit_rate@10",
        "ndcg@3",
        "ndcg@5",
        "ndcg@10",
        "doc_recall@1",
        "doc_recall@3",
        "doc_recall@5",
        "doc_recall@10",
        "doc_hit_rate@1",
        "doc_hit_rate@3",
        "doc_hit_rate@5",
        "doc_hit_rate@10",
        "elapsed_ms",
        "result_count",
    ]
    return {key: mean(per_query, key) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument(
        "--queries",
        default="../../../benchmarks/rag-benchmark/data/golden_queries/v2/queries.jsonl",
    )
    parser.add_argument("--output", default="results/product_rag_eval.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--with-generation", action="store_true")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--candidate-top-k",
        type=int,
        default=0,
        help="Override the online candidate pool; use 200 for v2.19 parity checks.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    query_path = Path(args.queries)
    if not query_path.is_absolute():
        query_path = (script_dir / query_path).resolve()
    if not query_path.exists() and "/v2/" in str(query_path):
        query_path = Path(str(query_path).replace("/v2/queries.jsonl", "/queries.jsonl"))
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (script_dir.parent / output_path).resolve()

    queries = load_queries(query_path, limit=args.limit)
    per_query = []
    failures = []
    started = time.time()
    for idx, query in enumerate(queries, start=1):
        question = query.get("query") or ""
        t0 = time.time()
        try:
            payload = call_rag(
                args.base_url,
                question,
                args.timeout_s,
                retrieve_only=not args.with_generation,
                top_k=args.top_k,
                candidate_top_k=args.candidate_top_k,
            )
            elapsed_ms = int((time.time() - t0) * 1000)
            per_query.append(evaluate_one(query, payload, elapsed_ms))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            failures.append({
                "qid": query.get("qid"),
                "query": question,
                "error": str(exc),
            })
        if idx % 10 == 0 or idx == len(queries):
            print(f"evaluated {idx}/{len(queries)}")

    summary = aggregate(per_query)
    output = {
        "schema_version": 1,
        "base_url": args.base_url,
        "query_path": str(query_path),
        "limit": int(args.limit or 0),
        "candidate_top_k": int(args.candidate_top_k or 0),
        "query_count": len(queries),
        "evaluated_count": len(per_query),
        "failure_count": len(failures),
        "duration_s": round(time.time() - started, 3),
        "summary": summary,
        "failures": failures,
        "per_query": per_query,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
