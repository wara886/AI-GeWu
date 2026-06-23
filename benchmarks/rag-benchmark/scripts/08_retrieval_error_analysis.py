#!/usr/bin/env python3
"""Explain Dense/BM25/Hybrid retrieval gaps without changing benchmark data."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_data import load_chunks, load_documents, load_golden_queries
from benchmark_artifacts import assert_artifact_current
from benchmark_policy import get_policy, resolve_project_path
from config import load_config
from retrieval.eval.metrics import evaluate_doc_level_retrieval, evaluate_retrieval, ndcg_at_k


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
            "rerank_score": item.get("rerank_score", 0.0),
            "exact_relevant": item.get("chunk_id") in relevant_chunks,
            "same_doc": item.get("doc_id") in relevant_docs,
        })
    return rows


def _hit_count(per_query: Iterable[Dict], key: str) -> int:
    return sum(1 for row in per_query if row["metrics"][key] > 0)


def _candidate_ceiling(
    *,
    results: List[Dict],
    relevant_chunks: Set[str],
    graded_relevant: Dict[str, int],
    relevant_docs: Set[str],
    candidate_k: int,
    oracle_k: int = 10,
) -> Dict:
    pool = results[:candidate_k]
    candidate_ids = {item.get("chunk_id") for item in pool}
    candidate_docs = {item.get("doc_id") for item in pool}
    oracle_ranked = sorted(
        pool,
        key=lambda item: graded_relevant.get(item.get("chunk_id"), 0),
        reverse=True,
    )
    return {
        f"candidate_recall@{candidate_k}": (
            len(relevant_chunks & candidate_ids) / len(relevant_chunks)
            if relevant_chunks
            else 0.0
        ),
        f"candidate_hit@{candidate_k}": 1.0 if relevant_chunks & candidate_ids else 0.0,
        f"candidate_doc_hit@{candidate_k}": 1.0 if relevant_docs & candidate_docs else 0.0,
        f"oracle_ndcg@{oracle_k}": ndcg_at_k(graded_relevant, oracle_ranked, oracle_k),
    }


def _mean_metric_rows(rows: Iterable[Dict]) -> Dict:
    rows = list(rows)
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row.get("metrics", {})})
    return {
        key: round(
            sum(float(row["metrics"].get(key, 0.0)) for row in rows) / len(rows),
            6,
        )
        for key in keys
    }


def _group_metric_rows(rows: List[Dict], field: str) -> Dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field, ""))].append(row)
    return {
        key: {
            "queries": len(group_rows),
            "metrics": _mean_metric_rows(group_rows),
        }
        for key, group_rows in sorted(grouped.items())
    }


def _relevant_count_bucket(count: int) -> str:
    if count <= 1:
        return "1"
    if count <= 3:
        return "2-3"
    if count <= 8:
        return "4-8"
    return "9+"


def _language_bucket(languages: Counter) -> str:
    keys = {key for key, count in languages.items() if key and count > 0}
    if not keys:
        return "unknown"
    if keys == {"en"}:
        return "en"
    if keys <= {"zh", "zh-CN", "zh-Hans"}:
        return "zh"
    return "mixed"


def _chunk_brief(chunk: Dict | None) -> Dict:
    chunk = chunk or {}
    return {
        "chunk_id": chunk.get("chunk_id", ""),
        "doc_id": chunk.get("doc_id", ""),
        "title": chunk.get("title", ""),
        "source_path": chunk.get("source_path", ""),
    }


def _build_low_ceiling_rows(rows: List[Dict], chunk_by_id: Dict[str, Dict], *, limit: int = 30) -> List[Dict]:
    ranked = sorted(
        rows,
        key=lambda row: (
            float(row.get("metrics", {}).get("candidate_recall@100", 0.0)),
            float(row.get("metrics", {}).get("oracle_ndcg@10", 0.0)),
            str(row.get("qid", "")),
        ),
    )
    output = []
    for row in ranked[:limit]:
        candidates = row.get("candidates", [])
        candidate_ids = {item.get("chunk_id") for item in candidates}
        relevant_chunks = list(row.get("relevant_chunks", []))
        missing = [
            _chunk_brief(chunk_by_id.get(chunk_id))
            for chunk_id in relevant_chunks
            if chunk_id not in candidate_ids
        ]
        top20 = [
            {
                **_chunk_brief(chunk_by_id.get(item.get("chunk_id"))),
                "rank": item.get("rank"),
                "score": item.get("score", 0.0),
            }
            for item in candidates[:20]
        ]
        output.append({
            "qid": row.get("qid", ""),
            "query": row.get("query", ""),
            "query_type": row.get("query_type", ""),
            "query_origin": row.get("query_origin", ""),
            "relevant_language_bucket": row.get("relevant_language_bucket", ""),
            "relevant_count": row.get("relevant_count", 0),
            "candidate_recall@100": row.get("metrics", {}).get("candidate_recall@100", 0.0),
            "oracle_ndcg@10": row.get("metrics", {}).get("oracle_ndcg@10", 0.0),
            "missing_relevant_chunks": json.dumps(missing, ensure_ascii=False),
            "top20_candidates": json.dumps(top20, ensure_ascii=False),
        })
    return output


def _write_low_ceiling_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "qid",
        "query",
        "query_type",
        "query_origin",
        "relevant_language_bucket",
        "relevant_count",
        "candidate_recall@100",
        "oracle_ndcg@10",
        "missing_relevant_chunks",
        "top20_candidates",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_weighted_params(results_dir: Path, model: str, config) -> Dict:
    metrics_path = results_dir / "retrieval_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        best = metrics.get("weighted_rrf_grid", {}).get(model, {}).get("best", {})
        params = best.get("params")
        if params:
            return params
    return {
        "dense_weight": config.rrf_dense_weight,
        "bm25_weight": config.rrf_bm25_weight,
        "rrf_k": config.rrf_constant_k,
        "fetch_multiplier": config.rrf_fetch_multiplier,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--queries")
    parser.add_argument("--model", default="bge")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--results-dir")
    parser.add_argument("--output")
    parser.add_argument("--candidate-neighbor-window", type=int, default=1)
    parser.add_argument("--candidate-max-n", type=int, default=100)
    parser.add_argument("--low-ceiling-output")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    config = load_config()
    policy = get_policy(args.benchmark_version)
    chunks_path = root / "data/chunks/chunks.jsonl"
    docs_path = root / "data/corpus/documents.jsonl"
    queries_path = resolve_project_path(root, args.queries or policy.default_queries)
    index_dir = root / "data/indexes"
    results_dir = resolve_project_path(root, args.results_dir or policy.default_results_dir)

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
    weighted_hybrid = None
    doc_window_candidates = None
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
        weighted_params = _load_weighted_params(results_dir, args.model, config)
        weighted_hybrid = HybridRetriever(
            dense,
            bm25,
            rrf_constant_k=int(weighted_params.get("rrf_k", config.rrf_constant_k)),
            top_k_fetch_multiplier=int(
                weighted_params.get("fetch_multiplier", config.rrf_fetch_multiplier)
            ),
            dense_weight=float(weighted_params.get("dense_weight", config.rrf_dense_weight)),
            bm25_weight=float(weighted_params.get("bm25_weight", config.rrf_bm25_weight)),
        )
        retrievers["weighted_hybrid"] = weighted_hybrid
        from retrieval.candidate_window import CandidateWindowRetriever

        doc_window_candidates = CandidateWindowRetriever(
            weighted_hybrid,
            chunks,
            mode="doc_window",
            neighbor_window=args.candidate_neighbor_window,
            candidate_max_n=args.candidate_max_n,
        )

    per_method = {name: [] for name in retrievers}
    per_query = []
    ceiling_rows = []
    doc_window_ceiling_rows = []
    low_ceiling_candidates = []
    for query in queries:
        relevant_chunks = set(query.get("relevant_chunks", {}))
        graded_relevant = query.get("relevant_chunks", {})
        relevant_docs = {
            chunk_by_id[chunk_id]["doc_id"]
            for chunk_id in relevant_chunks
            if chunk_id in chunk_by_id
        }
        relevant_languages = Counter(
            chunk_by_id[chunk_id].get("language", "")
            for chunk_id in relevant_chunks
            if chunk_id in chunk_by_id
        )
        row = {
            "qid": query["qid"],
            "query": query["query"],
            "query_type": query.get("query_type", ""),
            "query_origin": query.get("metadata", {}).get("query_origin", ""),
            "relevant_count": len(relevant_chunks),
            "relevant_count_bucket": _relevant_count_bucket(len(relevant_chunks)),
            "relevant_language_bucket": _language_bucket(relevant_languages),
            "relevant_chunks": sorted(relevant_chunks),
            "relevant_docs": sorted(relevant_docs),
            "methods": {},
        }
        for name, retriever in retrievers.items():
            results = retriever.search(query["query"], top_k=args.top_k)
            exact = evaluate_retrieval(
                results=results,
                relevant=relevant_chunks,
                graded_relevant=graded_relevant,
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
        if weighted_hybrid is not None:
            candidates = weighted_hybrid.search(query["query"], top_k=100)
            metrics = {}
            for candidate_k in (50, 100):
                metrics.update(_candidate_ceiling(
                    results=candidates,
                    relevant_chunks=relevant_chunks,
                    graded_relevant=graded_relevant,
                    relevant_docs=relevant_docs,
                    candidate_k=candidate_k,
                    oracle_k=10,
                ))
            ceiling_rows.append({
                "qid": query["qid"],
                "query_type": query.get("query_type", ""),
                "query_origin": query.get("metadata", {}).get("query_origin", ""),
                "relevant_count_bucket": _relevant_count_bucket(len(relevant_chunks)),
                "relevant_language_bucket": _language_bucket(relevant_languages),
                "metrics": metrics,
            })
        if doc_window_candidates is not None:
            candidates = doc_window_candidates.search(query["query"], top_k=50)
            metrics = {}
            for candidate_k in (50, 100):
                metrics.update(_candidate_ceiling(
                    results=candidates,
                    relevant_chunks=relevant_chunks,
                    graded_relevant=graded_relevant,
                    relevant_docs=relevant_docs,
                    candidate_k=candidate_k,
                    oracle_k=10,
                ))
            doc_window_ceiling_rows.append({
                "qid": query["qid"],
                "query_type": query.get("query_type", ""),
                "query_origin": query.get("metadata", {}).get("query_origin", ""),
                "relevant_count_bucket": _relevant_count_bucket(len(relevant_chunks)),
                "relevant_language_bucket": _language_bucket(relevant_languages),
                "metrics": metrics,
            })
            low_ceiling_candidates.append({
                "qid": query["qid"],
                "query": query["query"],
                "query_type": query.get("query_type", ""),
                "query_origin": query.get("metadata", {}).get("query_origin", ""),
                "relevant_count": len(relevant_chunks),
                "relevant_language_bucket": _language_bucket(relevant_languages),
                "relevant_chunks": sorted(relevant_chunks),
                "metrics": metrics,
                "candidates": _summarize_results(candidates, relevant_chunks, relevant_docs),
            })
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
    if "dense" in per_method and "weighted_hybrid" in per_method:
        dense_by_qid = {row["qid"]: row["metrics"] for row in per_method["dense"]}
        weighted_by_qid = {row["qid"]: row["metrics"] for row in per_method["weighted_hybrid"]}
        comparisons["weighted_hybrid_vs_dense"] = {
            "dense_better": [
                q["qid"] for q in queries
                if dense_by_qid[q["qid"]]["ndcg@10"] > weighted_by_qid[q["qid"]]["ndcg@10"]
            ],
            "weighted_better": [
                q["qid"] for q in queries
                if weighted_by_qid[q["qid"]]["ndcg@10"] > dense_by_qid[q["qid"]]["ndcg@10"]
            ],
            "weighted_lost_dense_exact_hit": [
                q["qid"] for q in queries
                if dense_by_qid[q["qid"]]["hit_rate@10"] > 0
                and weighted_by_qid[q["qid"]]["hit_rate@10"] == 0
            ],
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
        "candidate_pool_ceiling": {
            "summary": _mean_metric_rows(ceiling_rows),
            "by_query_type": _group_metric_rows(ceiling_rows, "query_type"),
            "by_query_origin": _group_metric_rows(ceiling_rows, "query_origin"),
            "by_relevant_count": _group_metric_rows(ceiling_rows, "relevant_count_bucket"),
            "by_relevant_language": _group_metric_rows(ceiling_rows, "relevant_language_bucket"),
        },
        "doc_window_candidate_pool_ceiling": {
            "config": {
                "source_top_k": 50,
                "neighbor_window": args.candidate_neighbor_window,
                "candidate_max_n": args.candidate_max_n,
            },
            "summary": _mean_metric_rows(doc_window_ceiling_rows),
            "by_query_type": _group_metric_rows(doc_window_ceiling_rows, "query_type"),
            "by_query_origin": _group_metric_rows(doc_window_ceiling_rows, "query_origin"),
            "by_relevant_count": _group_metric_rows(doc_window_ceiling_rows, "relevant_count_bucket"),
            "by_relevant_language": _group_metric_rows(doc_window_ceiling_rows, "relevant_language_bucket"),
        },
        "per_query": per_query,
    }

    output = resolve_project_path(
        root,
        args.output or f"{results_dir.as_posix()}/retrieval_error_analysis.json",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Retrieval error analysis saved to {output}")
    if args.low_ceiling_output:
        low_ceiling_path = resolve_project_path(root, args.low_ceiling_output)
        rows = _build_low_ceiling_rows(low_ceiling_candidates, chunk_by_id, limit=30)
        _write_low_ceiling_csv(low_ceiling_path, rows)
        print(f"Low-ceiling review CSV saved to {low_ceiling_path}")


if __name__ == "__main__":
    main()
