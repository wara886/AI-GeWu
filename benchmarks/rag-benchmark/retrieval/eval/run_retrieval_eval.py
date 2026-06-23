"""
Main retrieval evaluation script.

For each embedding model × retrieval method combination, runs all Golden Queries
and computes metrics. Outputs a consolidated JSON results file.
"""

import json
import os
from typing import Dict, List, Set

from tqdm import tqdm

from .metrics import evaluate_doc_level_retrieval, evaluate_retrieval, mean_metrics, ndcg_at_k
from ..dense import DenseRetriever
from ..bm25 import BM25Retriever
from ..hybrid import HybridRetriever
from ..query_rewrite import QueryRewriteRetriever
from ..reranker import RerankRetriever
from ..candidate_window import CandidateWindowRetriever


def evaluate_method(
    method_name: str,
    retriever,
    queries: List[Dict],
    recall_ks: List[int],
    ndcg_ks: List[int],
    hit_rate_ks: List[int],
    chunks_by_id: Dict[str, Dict] = None,
) -> Dict:
    """
    Run all queries through one retriever and compute aggregate metrics.

    Returns a dict with per-metric averages and per-query detail.
    """
    print(f"\nEvaluating {method_name}...")
    all_metrics = []
    exact_metrics = []
    doc_level_metrics = []
    chunks_by_id = chunks_by_id or {}

    for q in tqdm(queries, desc=method_name):
        qid = q["qid"]
        query_text = q["query"]

        # Ground truth
        relevant_set: Set[str] = set()
        graded: Dict[str, int] = {}

        for cid_str, score in q.get("relevant_chunks", {}).items():
            # Handle both "c_00321" and {"chunk_id": "c_00321"} formats
            if isinstance(cid_str, dict):
                cid = cid_str.get("chunk_id", "")
                score_val = score
            else:
                cid = cid_str
                score_val = score

            if score_val > 0:
                relevant_set.add(cid)
                graded[cid] = score_val

        # Run retrieval
        results = retriever.search(query_text, top_k=max(ndcg_ks + recall_ks + hit_rate_ks))

        exact = evaluate_retrieval(
            results=results,
            relevant=relevant_set,
            graded_relevant=graded,
            recall_ks=recall_ks,
            ndcg_ks=ndcg_ks,
            hit_rate_ks=hit_rate_ks,
        )
        relevant_doc_ids = {
            chunks_by_id[cid]["doc_id"]
            for cid in relevant_set
            if cid in chunks_by_id and chunks_by_id[cid].get("doc_id")
        }
        doc_level = evaluate_doc_level_retrieval(
            results=results,
            relevant_doc_ids=relevant_doc_ids,
            recall_ks=recall_ks,
            hit_rate_ks=hit_rate_ks,
        )
        metrics = {**exact, **doc_level}
        metrics["qid"] = qid
        metrics["exact_chunk_metrics"] = exact
        metrics["doc_level_metrics"] = doc_level
        all_metrics.append(metrics)
        exact_metrics.append(exact)
        doc_level_metrics.append(doc_level)

    # Aggregate
    avg = mean_metrics(all_metrics)
    avg["method"] = method_name
    exact_avg = mean_metrics(exact_metrics)
    exact_avg["method"] = method_name
    doc_avg = mean_metrics(doc_level_metrics)
    doc_avg["method"] = method_name

    return {
        "method": method_name,
        "aggregate": avg,
        "exact_chunk_metrics": exact_avg,
        "doc_level_metrics": doc_avg,
        "per_query": all_metrics,
    }


def run_retrieval_evaluation(
    dense_retriever,
    bm25_retriever,
    queries: List[Dict],
    config,
    output_path: str,
    weighted_hybrid_params: Dict = None,
    reranker=None,
    rerank_top_n: int = 50,
    rerank_score_cache: str | None = None,
    rerank_cache_readonly: bool = False,
    query_rewrites: Dict[str, List[str]] = None,
    candidate_context_mode: str = "topk",
    candidate_neighbor_window: int = 1,
    candidate_max_n: int = 100,
    rerank_input_mode: str = "raw",
):
    """
    Run all 3 retrieval methods for a given (embedding model / BM25) pair.

    Args:
        dense_retriever: DenseRetriever instance (or None to skip).
        bm25_retriever: BM25Retriever instance.
        queries: List of query dicts.
        config: Config object.
        output_path: Where to save results JSON.
    """
    recall_ks = config.recall_k_list
    ndcg_ks = config.ndcg_k_list
    hit_rate_ks = config.hit_rate_k_list

    results = {}
    runtime = {}
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in bm25_retriever._chunks}

    if dense_retriever is not None:
        results["dense"] = evaluate_method(
            dense_retriever.name,
            dense_retriever,
            queries,
            recall_ks,
            ndcg_ks,
            hit_rate_ks,
            chunks_by_id=chunks_by_id,
        )

    # BM25
    results["bm25"] = evaluate_method(
        bm25_retriever.name,
        bm25_retriever,
        queries,
        recall_ks,
        ndcg_ks,
        hit_rate_ks,
        chunks_by_id=chunks_by_id,
    )

    # Hybrid (if dense is available)
    if dense_retriever is not None:
        hybrid = HybridRetriever(
            dense_retriever,
            bm25_retriever,
            rrf_constant_k=config.rrf_constant_k,
            top_k_fetch_multiplier=config.rrf_fetch_multiplier,
            dense_weight=config.rrf_dense_weight,
            bm25_weight=config.rrf_bm25_weight,
        )
        results["hybrid"] = evaluate_method(
            hybrid.name,
            hybrid,
            queries,
            recall_ks,
            ndcg_ks,
            hit_rate_ks,
            chunks_by_id=chunks_by_id,
        )

    if dense_retriever is not None and weighted_hybrid_params:
        weighted_hybrid = HybridRetriever(
            dense_retriever,
            bm25_retriever,
            rrf_constant_k=int(weighted_hybrid_params.get("rrf_k", config.rrf_constant_k)),
            top_k_fetch_multiplier=int(
                weighted_hybrid_params.get("fetch_multiplier", config.rrf_fetch_multiplier)
            ),
            dense_weight=float(
                weighted_hybrid_params.get("dense_weight", config.rrf_dense_weight)
            ),
            bm25_weight=float(
                weighted_hybrid_params.get("bm25_weight", config.rrf_bm25_weight)
            ),
        )
        results["weighted_hybrid"] = evaluate_method(
            weighted_hybrid.name,
            weighted_hybrid,
            queries,
            recall_ks,
            ndcg_ks,
            hit_rate_ks,
            chunks_by_id=chunks_by_id,
        )
        if reranker is not None:
            reranked = RerankRetriever(
                weighted_hybrid,
                reranker,
                candidate_top_k=rerank_top_n,
                score_cache_path=rerank_score_cache,
                cache_readonly=rerank_cache_readonly,
                input_mode=rerank_input_mode,
                chunks=bm25_retriever._chunks,
            )
            results["weighted_hybrid_rerank"] = evaluate_method(
                reranked.name,
                reranked,
                queries,
                recall_ks,
                ndcg_ks,
                hit_rate_ks,
                chunks_by_id=chunks_by_id,
            )
            if reranked.cache_stats:
                runtime["weighted_hybrid_rerank_cache"] = reranked.cache_stats
            if candidate_context_mode == "doc_window":
                windowed = CandidateWindowRetriever(
                    weighted_hybrid,
                    bm25_retriever._chunks,
                    mode="doc_window",
                    neighbor_window=candidate_neighbor_window,
                    candidate_max_n=candidate_max_n,
                )
                windowed_reranked = RerankRetriever(
                    windowed,
                    reranker,
                    candidate_top_k=rerank_top_n,
                    score_cache_path=rerank_score_cache,
                    cache_readonly=rerank_cache_readonly,
                    input_mode=rerank_input_mode,
                    chunks=bm25_retriever._chunks,
                )
                results["weighted_hybrid_doc_window_rerank"] = evaluate_method(
                    windowed_reranked.name,
                    windowed_reranked,
                    queries,
                    recall_ks,
                    ndcg_ks,
                    hit_rate_ks,
                    chunks_by_id=chunks_by_id,
                )
                if windowed_reranked.cache_stats:
                    runtime["weighted_hybrid_doc_window_rerank_cache"] = (
                        windowed_reranked.cache_stats
                    )
        if query_rewrites:
            rewrite_retriever = QueryRewriteRetriever(
                weighted_hybrid,
                query_rewrites,
                rrf_k=int(weighted_hybrid_params.get("rrf_k", config.rrf_constant_k)),
                fetch_multiplier=1,
            )
            results["weighted_hybrid_rewrite"] = evaluate_method(
                rewrite_retriever.name,
                rewrite_retriever,
                queries,
                recall_ks,
                ndcg_ks,
                hit_rate_ks,
                chunks_by_id=chunks_by_id,
            )
            if reranker is not None:
                rewrite_reranked = RerankRetriever(
                    rewrite_retriever,
                    reranker,
                    candidate_top_k=rerank_top_n,
                    score_cache_path=rerank_score_cache,
                    cache_readonly=rerank_cache_readonly,
                    input_mode=rerank_input_mode,
                    chunks=bm25_retriever._chunks,
                )
                results["weighted_hybrid_rewrite_rerank"] = evaluate_method(
                    rewrite_reranked.name,
                    rewrite_reranked,
                    queries,
                    recall_ks,
                    ndcg_ks,
                    hit_rate_ks,
                    chunks_by_id=chunks_by_id,
                )
                if rewrite_reranked.cache_stats:
                    runtime["weighted_hybrid_rewrite_rerank_cache"] = (
                        rewrite_reranked.cache_stats
                    )

    # Summary
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    summary = {}
    for method, data in results.items():
        summary[method] = data["aggregate"]

    output = {
        "summary": summary,
        "details": results,
        "runtime": runtime,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {output_path}")

    # Print comparison table
    print("\n" + "=" * 80)
    print(f"{'Method':<35} {'NDCG@10':<10} {'MRR':<10} {'Recall@10':<12} {'HitRate@1':<10}")
    print("-" * 80)
    for method, agg in summary.items():
        print(
            f"{method:<35} "
            f"{agg.get('ndcg@10', 0):<10.4f} "
            f"{agg.get('mrr', 0):<10.4f} "
            f"{agg.get('recall@10', 0):<12.4f} "
            f"{agg.get('hit_rate@1', 0):<10.4f}"
        )
    print("=" * 80)

    return output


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


def _mean_numeric(rows: List[Dict]) -> Dict:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {
        key: sum(float(row.get(key, 0.0)) for row in rows) / len(rows)
        for key in keys
    }


def run_candidate_grid(
    *,
    dense_retriever,
    bm25_retriever,
    queries: List[Dict],
    config,
    weighted_hybrid_params: Dict,
    reranker,
    neighbor_windows: List[int],
    candidate_max_ns: List[int],
    rerank_top_ns: List[int],
    rerank_score_cache: str | None = None,
    rerank_cache_readonly: bool = False,
    rerank_input_mode: str = "raw",
) -> Dict:
    """Evaluate doc-window candidate acquisition grid with reranking."""
    recall_ks = config.recall_k_list
    ndcg_ks = config.ndcg_k_list
    hit_rate_ks = config.hit_rate_k_list
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in bm25_retriever._chunks}

    rows = []
    best = None
    for neighbor_window in neighbor_windows:
        for candidate_max_n in candidate_max_ns:
            for rerank_top_n in rerank_top_ns:
                weighted_hybrid = HybridRetriever(
                    dense_retriever,
                    bm25_retriever,
                    rrf_constant_k=int(weighted_hybrid_params.get("rrf_k", config.rrf_constant_k)),
                    top_k_fetch_multiplier=int(
                        weighted_hybrid_params.get("fetch_multiplier", config.rrf_fetch_multiplier)
                    ),
                    dense_weight=float(weighted_hybrid_params.get("dense_weight", config.rrf_dense_weight)),
                    bm25_weight=float(weighted_hybrid_params.get("bm25_weight", config.rrf_bm25_weight)),
                )
                windowed = CandidateWindowRetriever(
                    weighted_hybrid,
                    bm25_retriever._chunks,
                    mode="doc_window",
                    neighbor_window=int(neighbor_window),
                    candidate_max_n=int(candidate_max_n),
                )
                reranked = RerankRetriever(
                    windowed,
                    reranker,
                    candidate_top_k=int(rerank_top_n),
                    score_cache_path=rerank_score_cache,
                    cache_readonly=rerank_cache_readonly,
                    input_mode=rerank_input_mode,
                    chunks=bm25_retriever._chunks,
                )
                result = evaluate_method(
                    reranked.name,
                    reranked,
                    queries,
                    recall_ks,
                    ndcg_ks,
                    hit_rate_ks,
                    chunks_by_id=chunks_by_id,
                )

                ceiling_rows = []
                for query in queries:
                    relevant_chunks = {
                        chunk_id
                        for chunk_id, score in query.get("relevant_chunks", {}).items()
                        if score > 0
                    }
                    graded_relevant = dict(query.get("relevant_chunks", {}))
                    relevant_docs = {
                        chunks_by_id[chunk_id]["doc_id"]
                        for chunk_id in relevant_chunks
                        if chunk_id in chunks_by_id and chunks_by_id[chunk_id].get("doc_id")
                    }
                    candidates = windowed.search(query["query"], top_k=int(rerank_top_n))
                    ceiling_rows.append(_candidate_ceiling(
                        results=candidates,
                        relevant_chunks=relevant_chunks,
                        graded_relevant=graded_relevant,
                        relevant_docs=relevant_docs,
                        candidate_k=100,
                        oracle_k=10,
                    ))

                row = {
                    "params": {
                        "neighbor_window": int(neighbor_window),
                        "candidate_max_n": int(candidate_max_n),
                        "rerank_top_n": int(rerank_top_n),
                        "rerank_input_mode": rerank_input_mode,
                    },
                    "summary": result["aggregate"],
                    "candidate_ceiling": _mean_numeric(ceiling_rows),
                    "runtime": {
                        "cache": reranked.cache_stats,
                    },
                }
                rows.append(row)
                if best is None or row["summary"].get("ndcg@10", 0.0) > best["summary"].get("ndcg@10", 0.0):
                    best = row

    return {
        "schema_version": 1,
        "rows": rows,
        "best": best,
    }


def run_weighted_rrf_grid(
    dense_retriever,
    bm25_retriever,
    queries: List[Dict],
    config,
) -> Dict:
    recall_ks = config.recall_k_list
    ndcg_ks = config.ndcg_k_list
    hit_rate_ks = config.hit_rate_k_list
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in bm25_retriever._chunks}
    grid = config.weighted_rrf_grid
    rows = []
    best = None

    for dense_weight in grid.get("dense_weight", [1.0]):
        for bm25_weight in grid.get("bm25_weight", [0.1, 0.2, 0.3, 0.5]):
            for rrf_k in grid.get("rrf_k", [20, 60, 100]):
                for fetch_multiplier in grid.get("fetch_multiplier", [2, 5]):
                    retriever = HybridRetriever(
                        dense_retriever,
                        bm25_retriever,
                        rrf_constant_k=int(rrf_k),
                        top_k_fetch_multiplier=int(fetch_multiplier),
                        dense_weight=float(dense_weight),
                        bm25_weight=float(bm25_weight),
                    )
                    result = evaluate_method(
                        retriever.name,
                        retriever,
                        queries,
                        recall_ks,
                        ndcg_ks,
                        hit_rate_ks,
                        chunks_by_id=chunks_by_id,
                    )
                    params = {
                        "dense_weight": float(dense_weight),
                        "bm25_weight": float(bm25_weight),
                        "rrf_k": int(rrf_k),
                        "fetch_multiplier": int(fetch_multiplier),
                    }
                    row = {
                        "params": params,
                        "summary": result["aggregate"],
                    }
                    rows.append(row)
                    if best is None or row["summary"].get("ndcg@10", 0.0) > best["summary"].get("ndcg@10", 0.0):
                        best = row

    return {
        "schema_version": 1,
        "method": "weighted_rrf_grid",
        "best": best,
        "grid": rows,
    }
