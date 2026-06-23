#!/usr/bin/env python3
"""Explain Dense/BM25/Hybrid retrieval gaps without changing benchmark data."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_data import load_chunks, load_documents, load_golden_queries
from benchmark_artifacts import assert_artifact_current
from benchmark_policy import get_policy, resolve_project_path
from config import load_config
from retrieval.eval.metrics import evaluate_doc_level_retrieval, evaluate_retrieval


def _round_metrics(metrics: Dict) -> Dict:
    rounded = {}
    for key, value in metrics.items():
        rounded[key] = round(value, 6) if isinstance(value, float) else value
    return rounded


def _summarize_results(results: List[Dict], relevant_chunks: Set[str], relevant_docs: Set[str]) -> List[Dict]:
    rows = []
    for item in results:
        rows.append({
            "rank": item.get("rank"),
            "chunk_id": item.get("chunk_id"),
            "doc_id": item.get("doc_id"),
            "source": item.get("source", ""),
            "score": item.get("score", 0.0),
            "dense_score": item.get("dense_score", 0.0),
            "bm25_score": item.get("bm25_score", 0.0),
            "exact_relevant": item.get("chunk_id") in relevant_chunks,
            "same_doc": item.get("doc_id") in relevant_docs,
        })
    return rows


def _hit_count(per_query: Iterable[Dict], key: str) -> int:
    return sum(1 for row in per_query if row["metrics"][key] > 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--queries")
    parser.add_argument("--model", default="bge")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    config = load_config()
    policy = get_policy(args.benchmark_version)
    chunks_path = root / "data/chunks/chunks.jsonl"
    docs_path = root / "data/corpus/documents.jsonl"
    queries_path = resolve_project_path(root, args.queries or policy.default_queries)
    index_dir = root / "data/indexes"

    chunks = load_chunks(chunks_path, formal=True)
    documents = load_documents(docs_path, formal=True)
    queries = load_golden_queries(queries_path)
    chunk_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    mapping = {chunk["chunk_id"]: index for index, chunk in enumerate(chunks)}

    from retrieval.bm25 import BM25Retriever

    bm25_path = index_dir / "bm25.pkl"
    assert_artifact_current(bm25_path, chunks_path)
    bm25 = BM25Retriever.load(str(bm25_path), chunks, mapping)

    dense = None
    if args.model in config.embedding_models:
        index_path = index_dir / f"{args.model}.faiss"
        assert_artifact_current(index_path, chunks_path)
        model_cfg = config.embedding_models[args.model]
        if model_cfg.get("isolate_process", False):
            from retrieval.embedders import IsolatedEmbedder

            embedder = IsolatedEmbedder(args.model, model_cfg)
        elif args.model == "bge":
            from retrieval.embedders import BGEEmbedder

            embedder = BGEEmbedder(
                model_name=model_cfg.get("model_name", "BAAI/bge-m3"),
                device=model_cfg.get("device", "auto"),
                hf_mirror=model_cfg.get("hf_mirror", ""),
            )
        else:
            from retrieval.embedders import M3EEmbedder

            embedder = M3EEmbedder(model_name=model_cfg.get("model_name", "moka-ai/m3e-large"))

        import faiss
        from retrieval.dense import DenseRetriever

        dense = DenseRetriever(faiss.read_index(str(index_path)), embedder, chunks, mapping)

    from retrieval.hybrid import HybridRetriever

    retrievers = {"bm25": bm25}
    if dense is not None:
        retrievers["dense"] = dense
        retrievers["hybrid"] = HybridRetriever(
            dense,
            bm25,
            rrf_constant_k=config.rrf_constant_k,
            top_k_fetch_multiplier=config.rrf_fetch_multiplier,
            dense_weight=config.rrf_dense_weight,
            bm25_weight=config.rrf_bm25_weight,
        )

    per_method = {name: [] for name in retrievers}
    per_query = []
    for query in queries:
        relevant_chunks = set(query.get("relevant_chunks", {}))
        relevant_docs = {
            chunk_by_id[chunk_id]["doc_id"]
            for chunk_id in relevant_chunks
            if chunk_id in chunk_by_id
        }
        row = {
            "qid": query["qid"],
            "query": query["query"],
            "query_type": query.get("query_type", ""),
            "query_origin": query.get("metadata", {}).get("query_origin", ""),
            "relevant_chunks": sorted(relevant_chunks),
            "relevant_docs": sorted(relevant_docs),
            "methods": {},
        }
        for name, retriever in retrievers.items():
            results = retriever.search(query["query"], top_k=args.top_k)
            exact = evaluate_retrieval(
                results=results,
                relevant=relevant_chunks,
                graded_relevant=query.get("relevant_chunks", {}),
                recall_ks=[1, 3, 5, 10],
                ndcg_ks=[3, 5, 10],
                hit_rate_ks=[1, 3, 5, 10],
            )
            doc = evaluate_doc_level_retrieval(
                results=results,
                relevant_doc_ids=relevant_docs,
                recall_ks=[1, 3, 5, 10],
                hit_rate_ks=[1, 3, 5, 10],
            )
            metrics = {**exact, **doc}
            method_row = {
                "metrics": _round_metrics(metrics),
                "top_results": _summarize_results(results, relevant_chunks, relevant_docs),
            }
            row["methods"][name] = method_row
            per_method[name].append({"qid": query["qid"], "metrics": metrics})
        per_query.append(row)

    summary = {}
    for name, rows in per_method.items():
        summary[name] = {
            "exact_hit@10": _hit_count(rows, "hit_rate@10"),
            "doc_hit@10": _hit_count(rows, "doc_hit_rate@10"),
            "exact_hit@1": _hit_count(rows, "hit_rate@1"),
            "doc_hit@1": _hit_count(rows, "doc_hit_rate@1"),
        }

    comparisons = {}
    if "dense" in per_method and "hybrid" in per_method:
        dense_by_qid = {row["qid"]: row["metrics"] for row in per_method["dense"]}
        hybrid_by_qid = {row["qid"]: row["metrics"] for row in per_method["hybrid"]}
        dense_better = []
        hybrid_better = []
        hybrid_lost_dense_hit = []
        for query in queries:
            qid = query["qid"]
            dense_ndcg = dense_by_qid[qid]["ndcg@10"]
            hybrid_ndcg = hybrid_by_qid[qid]["ndcg@10"]
            if dense_ndcg > hybrid_ndcg:
                dense_better.append(qid)
            elif hybrid_ndcg > dense_ndcg:
                hybrid_better.append(qid)
            if dense_by_qid[qid]["hit_rate@10"] > 0 and hybrid_by_qid[qid]["hit_rate@10"] == 0:
                hybrid_lost_dense_hit.append(qid)
        comparisons = {
            "dense_better_than_hybrid": dense_better,
            "hybrid_better_than_dense": hybrid_better,
            "hybrid_lost_dense_exact_hit": hybrid_lost_dense_hit,
        }

    payload = {
        "schema_version": 1,
        "benchmark_version": policy.version,
        "corpus": {
            "documents": len(documents),
            "chunks": len(chunks),
            "document_languages": dict(Counter(doc.get("language", "") for doc in documents)),
            "relevant_chunk_languages": dict(Counter(
                chunk_by_id[chunk_id].get("language", "")
                for query in queries
                for chunk_id in query.get("relevant_chunks", {})
                if chunk_id in chunk_by_id
            )),
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_query": per_query,
    }

    output = resolve_project_path(
        root,
        args.output or f"{policy.default_results_dir}/retrieval_error_analysis.json",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Retrieval error analysis saved to {output}")


if __name__ == "__main__":
    main()
