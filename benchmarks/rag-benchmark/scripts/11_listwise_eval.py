#!/usr/bin/env python3
"""Evaluate cached listwise reranking over a frozen candidate audit JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config  # noqa: E402
from retrieval.eval.metrics import evaluate_retrieval, mean_metrics  # noqa: E402
from retrieval.llm_listwise import CachedListwiseReranker  # noqa: E402
from retrieval.reranker import require_complete_rerank_scores  # noqa: E402
from scripts.support.chat_model import (  # noqa: E402
    build_openai_client,
    choose_chat_model_name,
    resolve_chat_model_config,
)


def classify(rows):
    return {
        "miss": [row for row in rows if float(row["hit@10"]) == 0.0],
        "low_ndcg": [row for row in rows if float(row["ndcg@10"]) < 0.8],
        "multi_evidence_missing": [
            row for row in rows if int(row["relevant_count"]) > 1 and float(row["recall@10"]) < 1.0
        ],
        "ranking_error": [
            row for row in rows if row["relevant_ranks"] and int(row["relevant_ranks"][0]) > 1
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache", default="results/experiments/v2-20-learned-ranking/listwise_cache.jsonl")
    parser.add_argument("--chat-model", default="")
    parser.add_argument("--query-limit", type=int, default=0)
    parser.add_argument("--target-ndcg", type=float, default=0.8)
    args = parser.parse_args()

    candidate_path = Path(args.candidates).expanduser().resolve()
    items = [json.loads(line) for line in candidate_path.open(encoding="utf-8") if line.strip()]
    if args.query_limit > 0:
        items = items[: args.query_limit]
    require_complete_rerank_scores(
        [candidate for item in items for candidate in item["candidates"]],
        context=str(candidate_path),
    )

    config = load_config()
    chat_name = choose_chat_model_name(config, args.chat_model)
    chat_cfg = resolve_chat_model_config(config.chat_models, chat_name)
    reranker = CachedListwiseReranker(
        build_openai_client(chat_cfg),
        chat_cfg.model,
        (ROOT / args.cache).resolve() if not Path(args.cache).is_absolute() else Path(args.cache),
    )

    metric_rows = []
    diagnostic_rows = []
    for item in items:
        relevant = {chunk_id for chunk_id, score in item["graded_relevant"].items() if score > 0}
        ordered = reranker.rerank(item["query"], item["candidates"])
        ranked = ordered[:10]
        metrics = evaluate_retrieval(
            ranked,
            relevant,
            item["graded_relevant"],
            recall_ks=[1, 3, 5, 10],
            ndcg_ks=[3, 5, 10],
            hit_rate_ks=[1, 3, 5, 10],
        )
        metric_rows.append(metrics)
        relevant_ranks = [
            rank for rank, candidate in enumerate(ordered, start=1)
            if candidate.get("chunk_id") in relevant
        ]
        diagnostic_rows.append({
            "qid": item["qid"],
            "query": item["query"],
            "hit@10": metrics.get("hit_rate@10", 0.0),
            "recall@10": metrics.get("recall@10", 0.0),
            "ndcg@10": metrics.get("ndcg@10", 0.0),
            "relevant_count": len(relevant),
            "relevant_ranks": relevant_ranks,
            "top10": [candidate.get("chunk_id") for candidate in ranked],
        })

    aggregate = mean_metrics(metric_rows)
    diagnostics = classify(diagnostic_rows)
    payload = {
        "schema_version": 1,
        "candidate_artifact": str(candidate_path),
        "query_count": len(items),
        "model": chat_cfg.model,
        "metrics": aggregate,
        "target_ndcg@10": args.target_ndcg,
        "target_passed": len(items) > 0 and float(aggregate.get("ndcg@10") or 0.0) >= args.target_ndcg,
        "diagnostic_counts": {key: len(value) for key, value in diagnostics.items()},
        "diagnostics": diagnostics,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "query_count": payload["query_count"],
        "ndcg@10": aggregate.get("ndcg@10"),
        "recall@10": aggregate.get("recall@10"),
        "target_passed": payload["target_passed"],
        "output": str(output),
    }, ensure_ascii=False))
    return 0 if payload["target_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
