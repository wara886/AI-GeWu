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


def _extract_relevant(query: Dict) -> tuple[Set[str], Dict[str, int]]:
    relevant_set: Set[str] = set()
    graded: Dict[str, int] = {}
    for cid_str, score in query.get("relevant_chunks", {}).items():
        if isinstance(cid_str, dict):
            cid = cid_str.get("chunk_id", "")
            score_val = score
        else:
            cid = cid_str
            score_val = score
        if score_val > 0:
            relevant_set.add(cid)
            graded[cid] = score_val
    return relevant_set, graded


def evaluate_method_with_results(
    method_name: str,
    retriever,
    queries: List[Dict],
    recall_ks: List[int],
    ndcg_ks: List[int],
    hit_rate_ks: List[int],
    chunks_by_id: Dict[str, Dict] = None,
    result_top_k: int | None = None,
) -> Dict:
    """Evaluate a retriever while retaining top results for diagnostics."""
    print(f"\nEvaluating {method_name}...")
    all_metrics = []
    exact_metrics = []
    doc_level_metrics = []
    chunks_by_id = chunks_by_id or {}
    fetch_k = int(result_top_k or max(ndcg_ks + recall_ks + hit_rate_ks))

    for q in tqdm(queries, desc=method_name):
        qid = q["qid"]
        query_text = q["query"]
        relevant_set, graded = _extract_relevant(q)
        results = retriever.search(query_text, top_k=fetch_k)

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
        metrics["results"] = results
        all_metrics.append(metrics)
        exact_metrics.append(exact)
        doc_level_metrics.append(doc_level)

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
    enable_metadata_boost: bool = False,
    metadata_weight: float = 0.6,
    rerank_final_score_mode: str = "rerank",
    rerank_candidate_score_weight: float = 0.0,
    rerank_group_score_mode: str = "doc",
    rerank_group_score_weight: float = 0.0,
    rerank_group_score_top_n: int = 2,
    rerank_metadata_score_weight: float = 0.0,
    rewrite_original_weight: float = 1.0,
    rewrite_expansion_weight: float = 1.0,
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
    rerank_common_kwargs = {
        "group_score_mode": rerank_group_score_mode,
        "group_score_weight": rerank_group_score_weight,
        "group_score_top_n": rerank_group_score_top_n,
        "metadata_score_weight": rerank_metadata_score_weight,
    }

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
        metadata_fusion = None
        if enable_metadata_boost:
            from ..metadata_boost import MetadataFusionRetriever, MetadataKeywordRetriever

            metadata_fusion = MetadataFusionRetriever(
                weighted_hybrid,
                MetadataKeywordRetriever(bm25_retriever._chunks),
                rrf_k=int(weighted_hybrid_params.get("rrf_k", config.rrf_constant_k)),
                base_fetch_multiplier=int(
                    weighted_hybrid_params.get("fetch_multiplier", config.rrf_fetch_multiplier)
                ),
                metadata_weight=float(metadata_weight),
            )
            results["weighted_hybrid_metadata"] = evaluate_method(
                metadata_fusion.name,
                metadata_fusion,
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
            if rerank_final_score_mode != "rerank":
                fused_reranked = RerankRetriever(
                    weighted_hybrid,
                    reranker,
                    candidate_top_k=rerank_top_n,
                    score_cache_path=rerank_score_cache,
                    cache_readonly=rerank_cache_readonly,
                    input_mode=rerank_input_mode,
                    chunks=bm25_retriever._chunks,
                    final_score_mode=rerank_final_score_mode,
                    candidate_score_weight=rerank_candidate_score_weight,
                    **rerank_common_kwargs,
                )
                results["weighted_hybrid_rerank_fused"] = evaluate_method(
                    fused_reranked.name,
                    fused_reranked,
                    queries,
                    recall_ks,
                    ndcg_ks,
                    hit_rate_ks,
                    chunks_by_id=chunks_by_id,
                )
                if fused_reranked.cache_stats:
                    runtime["weighted_hybrid_rerank_fused_cache"] = (
                        fused_reranked.cache_stats
                    )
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
                if rerank_final_score_mode != "rerank":
                    windowed_fused_reranked = RerankRetriever(
                        windowed,
                        reranker,
                        candidate_top_k=rerank_top_n,
                        score_cache_path=rerank_score_cache,
                        cache_readonly=rerank_cache_readonly,
                        input_mode=rerank_input_mode,
                        chunks=bm25_retriever._chunks,
                        final_score_mode=rerank_final_score_mode,
                        candidate_score_weight=rerank_candidate_score_weight,
                        **rerank_common_kwargs,
                    )
                    results["weighted_hybrid_doc_window_rerank_fused"] = evaluate_method(
                        windowed_fused_reranked.name,
                        windowed_fused_reranked,
                        queries,
                        recall_ks,
                        ndcg_ks,
                        hit_rate_ks,
                        chunks_by_id=chunks_by_id,
                    )
                    if windowed_fused_reranked.cache_stats:
                        runtime["weighted_hybrid_doc_window_rerank_fused_cache"] = (
                            windowed_fused_reranked.cache_stats
                        )
            if metadata_fusion is not None:
                metadata_reranked = RerankRetriever(
                    metadata_fusion,
                    reranker,
                    candidate_top_k=rerank_top_n,
                    score_cache_path=rerank_score_cache,
                    cache_readonly=rerank_cache_readonly,
                    input_mode=rerank_input_mode,
                    chunks=bm25_retriever._chunks,
                )
                results["weighted_hybrid_metadata_rerank"] = evaluate_method(
                    metadata_reranked.name,
                    metadata_reranked,
                    queries,
                    recall_ks,
                    ndcg_ks,
                    hit_rate_ks,
                    chunks_by_id=chunks_by_id,
                )
                if metadata_reranked.cache_stats:
                    runtime["weighted_hybrid_metadata_rerank_cache"] = (
                        metadata_reranked.cache_stats
                    )
                if rerank_final_score_mode != "rerank":
                    metadata_fused_reranked = RerankRetriever(
                        metadata_fusion,
                        reranker,
                        candidate_top_k=rerank_top_n,
                        score_cache_path=rerank_score_cache,
                        cache_readonly=rerank_cache_readonly,
                        input_mode=rerank_input_mode,
                        chunks=bm25_retriever._chunks,
                        final_score_mode=rerank_final_score_mode,
                        candidate_score_weight=rerank_candidate_score_weight,
                        **rerank_common_kwargs,
                    )
                    results["weighted_hybrid_metadata_rerank_fused"] = evaluate_method(
                        metadata_fused_reranked.name,
                        metadata_fused_reranked,
                        queries,
                        recall_ks,
                        ndcg_ks,
                        hit_rate_ks,
                        chunks_by_id=chunks_by_id,
                    )
                    if metadata_fused_reranked.cache_stats:
                        runtime["weighted_hybrid_metadata_rerank_fused_cache"] = (
                            metadata_fused_reranked.cache_stats
                        )
                if candidate_context_mode == "doc_window":
                    metadata_windowed = CandidateWindowRetriever(
                        metadata_fusion,
                        bm25_retriever._chunks,
                        mode="doc_window",
                        neighbor_window=candidate_neighbor_window,
                        candidate_max_n=candidate_max_n,
                    )
                    metadata_windowed_reranked = RerankRetriever(
                        metadata_windowed,
                        reranker,
                        candidate_top_k=rerank_top_n,
                        score_cache_path=rerank_score_cache,
                        cache_readonly=rerank_cache_readonly,
                        input_mode=rerank_input_mode,
                        chunks=bm25_retriever._chunks,
                    )
                    results["weighted_hybrid_metadata_doc_window_rerank"] = (
                        evaluate_method(
                            metadata_windowed_reranked.name,
                            metadata_windowed_reranked,
                            queries,
                            recall_ks,
                            ndcg_ks,
                            hit_rate_ks,
                            chunks_by_id=chunks_by_id,
                        )
                    )
                    if metadata_windowed_reranked.cache_stats:
                        runtime[
                            "weighted_hybrid_metadata_doc_window_rerank_cache"
                        ] = metadata_windowed_reranked.cache_stats
                    if rerank_final_score_mode != "rerank":
                        metadata_windowed_fused_reranked = RerankRetriever(
                            metadata_windowed,
                            reranker,
                            candidate_top_k=rerank_top_n,
                            score_cache_path=rerank_score_cache,
                            cache_readonly=rerank_cache_readonly,
                            input_mode=rerank_input_mode,
                            chunks=bm25_retriever._chunks,
                            final_score_mode=rerank_final_score_mode,
                            candidate_score_weight=rerank_candidate_score_weight,
                            **rerank_common_kwargs,
                        )
                        results[
                            "weighted_hybrid_metadata_doc_window_rerank_fused"
                        ] = evaluate_method(
                            metadata_windowed_fused_reranked.name,
                            metadata_windowed_fused_reranked,
                            queries,
                            recall_ks,
                            ndcg_ks,
                            hit_rate_ks,
                            chunks_by_id=chunks_by_id,
                        )
                        if metadata_windowed_fused_reranked.cache_stats:
                            runtime[
                                "weighted_hybrid_metadata_doc_window_rerank_fused_cache"
                            ] = metadata_windowed_fused_reranked.cache_stats
        if query_rewrites:
            rewrite_retriever = QueryRewriteRetriever(
                weighted_hybrid,
                query_rewrites,
                rrf_k=int(weighted_hybrid_params.get("rrf_k", config.rrf_constant_k)),
                fetch_multiplier=1,
                original_weight=rewrite_original_weight,
                rewrite_weight=rewrite_expansion_weight,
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
                if rerank_final_score_mode != "rerank":
                    rewrite_fused_reranked = RerankRetriever(
                        rewrite_retriever,
                        reranker,
                        candidate_top_k=rerank_top_n,
                        score_cache_path=rerank_score_cache,
                        cache_readonly=rerank_cache_readonly,
                        input_mode=rerank_input_mode,
                        chunks=bm25_retriever._chunks,
                        final_score_mode=rerank_final_score_mode,
                        candidate_score_weight=rerank_candidate_score_weight,
                        **rerank_common_kwargs,
                    )
                    results["weighted_hybrid_rewrite_rerank_fused"] = evaluate_method(
                        rewrite_fused_reranked.name,
                        rewrite_fused_reranked,
                        queries,
                        recall_ks,
                        ndcg_ks,
                        hit_rate_ks,
                        chunks_by_id=chunks_by_id,
                    )
                    if rewrite_fused_reranked.cache_stats:
                        runtime["weighted_hybrid_rewrite_rerank_fused_cache"] = (
                            rewrite_fused_reranked.cache_stats
                        )
            if candidate_context_mode == "doc_window":
                rewrite_windowed = CandidateWindowRetriever(
                    rewrite_retriever,
                    bm25_retriever._chunks,
                    mode="doc_window",
                    neighbor_window=candidate_neighbor_window,
                    candidate_max_n=candidate_max_n,
                )
                results["weighted_hybrid_rewrite_doc_window"] = evaluate_method(
                    rewrite_windowed.name,
                    rewrite_windowed,
                    queries,
                    recall_ks,
                    ndcg_ks,
                    hit_rate_ks,
                    chunks_by_id=chunks_by_id,
                )
                if reranker is not None:
                    rewrite_windowed_reranked = RerankRetriever(
                        rewrite_windowed,
                        reranker,
                        candidate_top_k=rerank_top_n,
                        score_cache_path=rerank_score_cache,
                        cache_readonly=rerank_cache_readonly,
                        input_mode=rerank_input_mode,
                        chunks=bm25_retriever._chunks,
                    )
                    results["weighted_hybrid_rewrite_doc_window_rerank"] = (
                        evaluate_method(
                            rewrite_windowed_reranked.name,
                            rewrite_windowed_reranked,
                            queries,
                            recall_ks,
                            ndcg_ks,
                            hit_rate_ks,
                            chunks_by_id=chunks_by_id,
                        )
                    )
                    if rewrite_windowed_reranked.cache_stats:
                        runtime["weighted_hybrid_rewrite_doc_window_rerank_cache"] = (
                            rewrite_windowed_reranked.cache_stats
                        )
                    if rerank_final_score_mode != "rerank":
                        rewrite_windowed_fused_reranked = RerankRetriever(
                            rewrite_windowed,
                            reranker,
                            candidate_top_k=rerank_top_n,
                            score_cache_path=rerank_score_cache,
                            cache_readonly=rerank_cache_readonly,
                            input_mode=rerank_input_mode,
                            chunks=bm25_retriever._chunks,
                            final_score_mode=rerank_final_score_mode,
                            candidate_score_weight=rerank_candidate_score_weight,
                            **rerank_common_kwargs,
                        )
                        results["weighted_hybrid_rewrite_doc_window_rerank_fused"] = (
                            evaluate_method(
                                rewrite_windowed_fused_reranked.name,
                                rewrite_windowed_fused_reranked,
                                queries,
                                recall_ks,
                                ndcg_ks,
                                hit_rate_ks,
                                chunks_by_id=chunks_by_id,
                            )
                        )
                        if rewrite_windowed_fused_reranked.cache_stats:
                            runtime[
                                "weighted_hybrid_rewrite_doc_window_rerank_fused_cache"
                            ] = rewrite_windowed_fused_reranked.cache_stats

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
    rerank_final_score_mode: str = "rerank",
    rerank_candidate_score_weight: float = 0.0,
    rerank_candidate_score_weights: List[float] | None = None,
    rerank_group_score_mode: str = "doc",
    rerank_group_score_weight: float = 0.0,
    rerank_group_score_weights: List[float] | None = None,
    rerank_group_score_top_n: int = 2,
    rerank_group_score_top_ns: List[int] | None = None,
    rerank_metadata_score_weight: float = 0.0,
    rerank_metadata_score_weights: List[float] | None = None,
    enable_metadata_boost: bool = False,
    metadata_weight: float = 0.6,
    metadata_weights: List[float] | None = None,
) -> Dict:
    """Evaluate doc-window candidate acquisition grid with reranking."""
    recall_ks = config.recall_k_list
    ndcg_ks = config.ndcg_k_list
    hit_rate_ks = config.hit_rate_k_list
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in bm25_retriever._chunks}
    candidate_score_weights = (
        [float(value) for value in rerank_candidate_score_weights]
        if rerank_candidate_score_weights is not None
        else [float(rerank_candidate_score_weight)]
    )
    if not candidate_score_weights:
        candidate_score_weights = [float(rerank_candidate_score_weight)]
    if rerank_final_score_mode == "rerank":
        candidate_score_weights = [0.0]
    group_score_weights = (
        [float(value) for value in rerank_group_score_weights]
        if rerank_group_score_weights is not None
        else [float(rerank_group_score_weight)]
    )
    if not group_score_weights:
        group_score_weights = [float(rerank_group_score_weight)]
    group_score_top_ns = (
        [int(value) for value in rerank_group_score_top_ns]
        if rerank_group_score_top_ns is not None
        else [int(rerank_group_score_top_n)]
    )
    if not group_score_top_ns:
        group_score_top_ns = [int(rerank_group_score_top_n)]
    if rerank_final_score_mode != "rerank_candidate_group_z":
        group_score_weights = [0.0]
        group_score_top_ns = [int(rerank_group_score_top_n)]
    metadata_score_weights = (
        [float(value) for value in rerank_metadata_score_weights]
        if rerank_metadata_score_weights is not None
        else [float(rerank_metadata_score_weight)]
    )
    if not metadata_score_weights:
        metadata_score_weights = [float(rerank_metadata_score_weight)]
    if rerank_final_score_mode == "rerank":
        metadata_score_weights = [0.0]
    metadata_weight_values = (
        [float(value) for value in metadata_weights]
        if metadata_weights is not None
        else [float(metadata_weight)]
    )
    if not metadata_weight_values:
        metadata_weight_values = [float(metadata_weight)]
    if not enable_metadata_boost:
        metadata_weight_values = [0.0]

    rows = []
    best = None
    for neighbor_window in neighbor_windows:
        for candidate_max_n in candidate_max_ns:
            for rerank_top_n in rerank_top_ns:
                for metadata_weight_value in metadata_weight_values:
                    for candidate_score_weight in candidate_score_weights:
                        for group_score_weight in group_score_weights:
                            for group_score_top_n in group_score_top_ns:
                                for metadata_score_weight in metadata_score_weights:
                                    weighted_hybrid = HybridRetriever(
                                        dense_retriever,
                                        bm25_retriever,
                                        rrf_constant_k=int(
                                            weighted_hybrid_params.get(
                                                "rrf_k",
                                                config.rrf_constant_k,
                                            )
                                        ),
                                        top_k_fetch_multiplier=int(
                                            weighted_hybrid_params.get(
                                                "fetch_multiplier",
                                                config.rrf_fetch_multiplier,
                                            )
                                        ),
                                        dense_weight=float(
                                            weighted_hybrid_params.get(
                                                "dense_weight",
                                                config.rrf_dense_weight,
                                            )
                                        ),
                                        bm25_weight=float(
                                            weighted_hybrid_params.get(
                                                "bm25_weight",
                                                config.rrf_bm25_weight,
                                            )
                                        ),
                                    )
                                    base_retriever = weighted_hybrid
                                    if enable_metadata_boost:
                                        from ..metadata_boost import (
                                            MetadataFusionRetriever,
                                            MetadataKeywordRetriever,
                                        )

                                        base_retriever = MetadataFusionRetriever(
                                            weighted_hybrid,
                                            MetadataKeywordRetriever(bm25_retriever._chunks),
                                            rrf_k=int(
                                                weighted_hybrid_params.get(
                                                    "rrf_k",
                                                    config.rrf_constant_k,
                                                )
                                            ),
                                            base_fetch_multiplier=int(
                                                weighted_hybrid_params.get(
                                                    "fetch_multiplier",
                                                    config.rrf_fetch_multiplier,
                                                )
                                            ),
                                            metadata_weight=float(metadata_weight_value),
                                        )
                                    windowed = CandidateWindowRetriever(
                                        base_retriever,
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
                                        final_score_mode=rerank_final_score_mode,
                                        candidate_score_weight=float(candidate_score_weight),
                                        group_score_mode=rerank_group_score_mode,
                                        group_score_weight=float(group_score_weight),
                                        group_score_top_n=int(group_score_top_n),
                                        metadata_score_weight=float(metadata_score_weight),
                                    )
                                    result = evaluate_method_with_results(
                                        reranked.name,
                                        reranked,
                                        queries,
                                        recall_ks,
                                        ndcg_ks,
                                        hit_rate_ks,
                                        chunks_by_id=chunks_by_id,
                                        result_top_k=max(100, int(rerank_top_n)),
                                    )

                                    ceiling_rows = []
                                    for query, query_result in zip(queries, result["per_query"]):
                                        relevant_chunks, graded_relevant = _extract_relevant(query)
                                        relevant_docs = {
                                            chunks_by_id[chunk_id]["doc_id"]
                                            for chunk_id in relevant_chunks
                                            if chunk_id in chunks_by_id
                                            and chunks_by_id[chunk_id].get("doc_id")
                                        }
                                        ceiling_rows.append(_candidate_ceiling(
                                            results=query_result.get("results", []),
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
                                            "rerank_final_score_mode": rerank_final_score_mode,
                                            "rerank_candidate_score_weight": float(candidate_score_weight),
                                            "rerank_group_score_mode": rerank_group_score_mode,
                                            "rerank_group_score_weight": float(group_score_weight),
                                            "rerank_group_score_top_n": int(group_score_top_n),
                                            "rerank_metadata_score_weight": float(metadata_score_weight),
                                            "metadata_boost_enabled": bool(enable_metadata_boost),
                                            "metadata_weight": float(metadata_weight_value),
                                        },
                                        "summary": result["aggregate"],
                                        "candidate_ceiling": _mean_numeric(ceiling_rows),
                                        "runtime": {
                                            "cache": reranked.cache_stats,
                                        },
                                    }
                                    rows.append(row)
                                    if (
                                        best is None
                                        or row["summary"].get("ndcg@10", 0.0)
                                        > best["summary"].get("ndcg@10", 0.0)
                                    ):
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
