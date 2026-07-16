#!/usr/bin/env python3
"""Scan final ranking fusion strategies over cached reranker scores.

This script does not call the reranker model. It rebuilds the candidate pool,
loads cached cross-encoder scores, and tests whether blending reranker rank with
candidate acquisition signals improves strict retrieval metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from collections import defaultdict
from typing import Callable, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_artifacts import assert_artifact_current
from benchmark_data import load_chunks, load_documents, load_golden_queries
from benchmark_policy import get_policy, resolve_project_path
from config import load_config
from retrieval.bm25 import BM25Retriever
from retrieval.candidate_window import CandidateWindowRetriever
from retrieval.chunker import enrich_flat_chunks_with_parent_sections
from retrieval.dense import DenseRetriever
from retrieval.eval.metrics import evaluate_retrieval, mean_metrics
from retrieval.hybrid import HybridRetriever
from retrieval.metadata_boost import MetadataFusionRetriever, MetadataKeywordRetriever
from retrieval.query_rewrite import QueryRewriteRetriever
from retrieval.query_variants import build_query_variant_map, has_rerank_query_expansion
from retrieval.reranker import (
    RerankScoreCache,
    metadata_context_text,
    rerank_score_coverage,
    require_complete_rerank_scores,
    text_sha256,
)


def _round_metrics(metrics: Dict) -> Dict:
    return {
        key: round(value, 6) if isinstance(value, float) else value
        for key, value in metrics.items()
    }


def _normalize(rows: List[Dict], value_key: str, output_key: str) -> None:
    values = [float(row.get(value_key, 0.0)) for row in rows]
    if not values:
        return
    mean = statistics.mean(values)
    stdev = statistics.pstdev(values) or 1.0
    for row in rows:
        row[output_key] = (float(row.get(value_key, 0.0)) - mean) / stdev


def _evaluate_sorted(
    per_query_candidates: List[Dict],
    *,
    name: str,
    key_fn: Callable[[Dict], float | tuple],
    doc_cap: Optional[int] = None,
) -> Dict:
    rows = []
    for item in per_query_candidates:
        ranked = _rank_candidates(
            item["candidates"],
            key_fn=key_fn,
            top_k=10,
            doc_cap=doc_cap,
        )
        for rank, result in enumerate(ranked, start=1):
            result["rank"] = rank
        rows.append(
            evaluate_retrieval(
                results=ranked,
                relevant=item["relevant_chunks"],
                graded_relevant=item["graded_relevant"],
                recall_ks=[1, 3, 5, 10],
                ndcg_ks=[3, 5, 10],
                hit_rate_ks=[1, 3, 5, 10],
            )
        )
    metrics = mean_metrics(rows)
    metrics["method"] = name
    return metrics


def _rank_candidates(
    candidates: List[Dict],
    *,
    key_fn: Callable[[Dict], float | tuple],
    top_k: int,
    doc_cap: Optional[int] = None,
) -> List[Dict]:
    ordered = sorted(candidates, key=key_fn, reverse=True)
    if doc_cap is None or int(doc_cap) <= 0:
        return [dict(row) for row in ordered[:top_k]]

    selected = []
    doc_counts: Dict[str, int] = defaultdict(int)
    for row in ordered:
        doc_id = str(row.get("doc_id") or row.get("chunk_id") or "")
        if doc_counts[doc_id] >= int(doc_cap):
            continue
        selected.append(dict(row))
        doc_counts[doc_id] += 1
        if len(selected) >= top_k:
            break
    return selected


def _limit_rerank_candidates(rows: List[Dict], rerank_top_n: int) -> List[Dict]:
    """Limit expanded recall rows to the product cross-encoder contract."""
    limit = max(1, int(rerank_top_n or 1))
    return [dict(row) for row in rows[:limit]]


def _search_candidate_union(
    retriever,
    *,
    query: str,
    variants: List[str],
    top_k: int,
    rrf_k: int,
    rewrite_weight: float,
) -> List[Dict]:
    """Union original and deterministic-variant recall before reranking."""
    if not variants:
        return retriever.search(query, top_k=top_k)
    expanded = QueryRewriteRetriever(
        retriever,
        rewrites_by_query={query: variants},
        rrf_k=rrf_k,
        fetch_multiplier=1,
        original_weight=1.0,
        rewrite_weight=rewrite_weight,
    )
    return expanded.search(query, top_k=top_k)


def _build_rerank_query(query: str, variants: List[str], mode: str) -> str:
    """Build a deterministic cross-lingual reranker query without changing recall."""
    normalized_mode = str(mode or "original").strip().lower()
    if normalized_mode == "original":
        return query
    if normalized_mode != "original_plus_variants":
        raise ValueError(f"unsupported rerank query mode: {mode}")
    if not has_rerank_query_expansion(query):
        return query
    hints = [str(value).strip() for value in variants if str(value).strip()][:2]
    if not hints:
        return query
    return f"{query}\nRetrieval terminology: {' ; '.join(hints)}"


def _build_dense_retriever(root: Path, chunks: List[Dict], mapping: Dict[str, int], config):
    import faiss

    model_cfg = config.embedding_models["bge"]
    index_path = root / "data/indexes/bge.faiss"
    chunks_path = root / "data/chunks/chunks.jsonl"
    assert_artifact_current(index_path, chunks_path)
    if model_cfg.get("isolate_process", False):
        from retrieval.embedders import IsolatedEmbedder

        embedder = IsolatedEmbedder("bge", model_cfg)
    else:
        from retrieval.embedders import BGEEmbedder

        embedder = BGEEmbedder(
            model_name=model_cfg.get("model_name", "BAAI/bge-m3"),
            device=model_cfg.get("device", "auto"),
            hf_mirror=model_cfg.get("hf_mirror", ""),
        )
    return DenseRetriever(faiss.read_index(str(index_path)), embedder, chunks, mapping), embedder


def _load_weighted_params(results_dir: Path, config) -> Dict:
    metrics_path = results_dir / "retrieval_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        best = metrics.get("weighted_rrf_grid", {}).get("bge", {}).get("best", {})
        params = best.get("params")
        if params:
            return params
    return {
        "dense_weight": config.rrf_dense_weight,
        "bm25_weight": config.rrf_bm25_weight,
        "rrf_k": config.rrf_constant_k,
        "fetch_multiplier": config.rrf_fetch_multiplier,
    }


def _build_candidates(args, root: Path, config) -> tuple[List[Dict], Dict]:
    policy = get_policy(args.benchmark_version)
    chunks_path = root / "data/chunks/chunks.jsonl"
    chunks = load_chunks(chunks_path, formal=True)
    if getattr(args, "enrich_parent_context", False):
        documents = load_documents(root / "data/corpus/documents.jsonl", formal=True)
        chunks = enrich_flat_chunks_with_parent_sections(
            chunks,
            documents,
            parent_chunk_size=config.parent_chunk_size,
            parent_chunk_overlap=config.parent_chunk_overlap,
        )
    queries = load_golden_queries(resolve_project_path(root, args.queries or policy.default_queries))
    mapping = {chunk["chunk_id"]: index for index, chunk in enumerate(chunks)}

    bm25_path = root / "data/indexes/bm25.pkl"
    assert_artifact_current(bm25_path, chunks_path)
    bm25 = BM25Retriever.load(str(bm25_path), chunks, mapping)
    dense, embedder = _build_dense_retriever(root, chunks, mapping, config)
    weighted_params = _load_weighted_params(resolve_project_path(root, args.weighted_results_dir), config)
    weighted = HybridRetriever(
        dense,
        bm25,
        rrf_constant_k=int(weighted_params.get("rrf_k", config.rrf_constant_k)),
        top_k_fetch_multiplier=int(
            weighted_params.get("fetch_multiplier", config.rrf_fetch_multiplier)
        ),
        dense_weight=float(weighted_params.get("dense_weight", config.rrf_dense_weight)),
        bm25_weight=float(weighted_params.get("bm25_weight", config.rrf_bm25_weight)),
    )
    base_retriever = weighted
    if args.enable_metadata_boost:
        base_retriever = MetadataFusionRetriever(
            weighted,
            MetadataKeywordRetriever(chunks),
            rrf_k=int(weighted_params.get("rrf_k", config.rrf_constant_k)),
            base_fetch_multiplier=int(
                weighted_params.get("fetch_multiplier", config.rrf_fetch_multiplier)
            ),
            metadata_weight=float(args.metadata_weight),
        )
    query_variant_count = 0
    query_variants = {}
    if getattr(args, "enable_query_variants", False):
        query_variants = build_query_variant_map(
            queries,
            max_variants=int(getattr(args, "max_query_variants", 6)),
            enable_routes=bool(getattr(args, "enable_query_routes", False)),
            grounded_only=True,
        )
        query_variant_count = len(query_variants)
    windowed = CandidateWindowRetriever(
        base_retriever,
        chunks,
        mode="doc_window",
        neighbor_window=args.candidate_neighbor_window,
        candidate_max_n=args.candidate_max_n,
    )
    chunks_by_id = {str(chunk.get("chunk_id") or ""): chunk for chunk in chunks}
    chunks_by_doc: Dict[str, List[Dict]] = defaultdict(list)
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id") or "")
        if doc_id:
            chunks_by_doc[doc_id].append(chunk)
    for doc_chunks in chunks_by_doc.values():
        doc_chunks.sort(
            key=lambda chunk: (
                int((chunk.get("metadata") or {}).get("chunk_start", 0) or 0),
                str(chunk.get("chunk_id") or ""),
            )
        )

    reranker_model_id = config.reranker_model_id
    reranker_max_length = config.reranker_max_length
    cache = RerankScoreCache(
        resolve_project_path(root, args.rerank_score_cache),
        readonly=not bool(args.fill_cache_misses),
    )
    per_query_candidates = []
    pending_rerank_batches = []
    expanded_rerank_queries = 0
    missing_scores = 0
    filled_scores = 0
    for query in queries:
        variants = query_variants.get(query["query"], [])
        rerank_query_text = _build_rerank_query(
            query["query"],
            variants,
            str(getattr(args, "rerank_query_mode", "original") or "original"),
        )
        expanded_rerank_queries += int(rerank_query_text != query["query"])
        candidate_fetch_k = max(int(args.result_top_k), int(args.rerank_top_n))
        candidates = _limit_rerank_candidates(
            _search_candidate_union(
                windowed,
                query=query["query"],
                variants=variants,
                top_k=candidate_fetch_k,
                rrf_k=int(weighted_params.get("rrf_k", config.rrf_constant_k)),
                rewrite_weight=float(getattr(args, "query_variant_weight", 0.6)),
            ),
            args.rerank_top_n,
        )
        variant_scores: Dict[str, float] = defaultdict(float)
        variant_best_rank: Dict[str, int] = {}
        variant_match_count: Dict[str, int] = defaultdict(int)
        for variant in variants:
            for rank, candidate in enumerate(base_retriever.search(variant, top_k=candidate_fetch_k), start=1):
                chunk_id = str(candidate.get("chunk_id") or "")
                if not chunk_id:
                    continue
                variant_scores[chunk_id] += float(getattr(args, "query_variant_weight", 0.6)) / (
                    int(weighted_params.get("rrf_k", config.rrf_constant_k)) + rank
                )
                variant_best_rank[chunk_id] = min(rank, variant_best_rank.get(chunk_id, rank))
                variant_match_count[chunk_id] += 1
        enriched = []
        missing_pairs = []
        missing_indices = []
        for index, candidate in enumerate(candidates, start=1):
            rerank_input_mode = str(
                getattr(args, "rerank_input_mode", "metadata_context") or "metadata_context"
            )
            if rerank_input_mode == "metadata_context":
                rerank_text = metadata_context_text(
                    candidate,
                    chunks_by_id,
                    chunks_by_doc,
                    neighbor_window=int(getattr(args, "rerank_input_neighbor_window", 1) or 0),
                )
                rerank_input_sha256 = text_sha256(rerank_text)
            elif rerank_input_mode == "raw":
                rerank_text = str(candidate.get("text") or "")
                rerank_input_sha256 = ""
            else:
                raise ValueError(f"unsupported rerank input mode: {rerank_input_mode}")
            score = cache.get(
                rerank_query_text,
                str(candidate.get("chunk_id") or ""),
                reranker_model_id,
                reranker_max_length,
                rerank_input_sha256,
            )
            if score is None:
                missing_scores += 1
            row = dict(candidate)
            row["candidate_rank"] = index
            row["source_rank"] = int(candidate.get("candidate_source_rank") or index)
            row["rerank_score"] = float(score) if score is not None else None
            row["rerank_input_mode"] = rerank_input_mode
            row["rerank_input_sha256"] = rerank_input_sha256
            row["pre_score"] = float(candidate.get("score", 0.0))
            row["metadata_score"] = _metadata_score(candidate)
            row["variant_score"] = float(variant_scores.get(str(candidate.get("chunk_id") or ""), 0.0))
            row["variant_best_rank"] = int(variant_best_rank.get(str(candidate.get("chunk_id") or ""), 9999))
            row["variant_match_count"] = int(variant_match_count.get(str(candidate.get("chunk_id") or ""), 0))
            row["group_doc_key"] = _group_key(row, "doc")
            row["group_source_key"] = _group_key(row, "source")
            row["group_parent_key"] = _group_key(row, "parent")
            row["group_section_key"] = _group_key(row, "section")
            if score is None:
                scoring_row = dict(row)
                scoring_row["text"] = rerank_text
                missing_pairs.append(scoring_row)
                missing_indices.append(len(enriched))
            enriched.append(row)
        if missing_pairs:
            pending_rerank_batches.append((rerank_query_text, enriched, missing_indices, missing_pairs))
        per_query_candidates.append({
            "qid": query["qid"],
            "query": query["query"],
            "relevant_chunks": {
                chunk_id
                for chunk_id, score in query.get("relevant_chunks", {}).items()
                if score > 0
            },
            "graded_relevant": dict(query.get("relevant_chunks", {})),
            "candidates": enriched,
        })

    try:
        embedder.close()
    except AttributeError:
        pass

    live_reranker = None
    if args.fill_cache_misses and pending_rerank_batches:
        from retrieval.reranker import IsolatedReranker

        live_reranker = IsolatedReranker(
            model_name=reranker_model_id,
            batch_size=int(getattr(args, "reranker_batch_size", 8) or 8),
            max_length=reranker_max_length,
        )
        try:
            for query_text, enriched, missing_indices, missing_pairs in pending_rerank_batches:
                live_scores = live_reranker.score(query_text, missing_pairs)
                if len(live_scores) != len(missing_pairs):
                    raise ValueError(
                        f"reranker returned {len(live_scores)} scores for "
                        f"{len(missing_pairs)} missing pairs"
                    )
                for row_index, pair, live_score in zip(missing_indices, missing_pairs, live_scores):
                    value = float(live_score)
                    enriched[row_index]["rerank_score"] = value
                    cache.put(
                        query_text,
                        str(pair.get("chunk_id") or ""),
                        reranker_model_id,
                        reranker_max_length,
                        value,
                        str(pair.get("rerank_input_sha256") or ""),
                    )
                    filled_scores += 1
        finally:
            live_reranker.close()

    for item in per_query_candidates:
        candidates = item["candidates"]
        for row in candidates:
            if row["rerank_score"] is None:
                row["rerank_score"] = -1000.0
        candidates.sort(key=lambda row: row["rerank_score"], reverse=True)
        for rank, row in enumerate(candidates, start=1):
            row["rerank_rank"] = rank
        _normalize(candidates, "rerank_score", "rerank_z")
        _normalize(candidates, "pre_score", "pre_z")
        _normalize(candidates, "metadata_score", "metadata_z")
        _normalize(candidates, "variant_score", "variant_z")
    flat_candidates = [candidate for item in per_query_candidates for candidate in item["candidates"]]
    score_coverage = rerank_score_coverage(flat_candidates)
    if bool(getattr(args, "require_complete_rerank_scores", True)):
        require_complete_rerank_scores(flat_candidates, context="benchmark candidates")
    runtime = {
        "candidate_queries": len(per_query_candidates),
        "candidate_count": sum(len(item["candidates"]) for item in per_query_candidates),
        "missing_rerank_scores": missing_scores,
        "filled_rerank_scores": filled_scores,
        "execution_phases": ["candidate_acquisition", "reranker_cache_fill", "ranking"],
        "cache": cache.stats(),
        "reranker_model_id": reranker_model_id,
        "reranker_max_length": reranker_max_length,
        "reranker_batch_size": int(getattr(args, "reranker_batch_size", 8) or 8),
        "reranker_input_mode": str(
            getattr(args, "rerank_input_mode", "metadata_context") or "metadata_context"
        ),
        "reranker_input_neighbor_window": int(
            getattr(args, "rerank_input_neighbor_window", 1) or 0
        ),
        "reranker_query_mode": str(getattr(args, "rerank_query_mode", "original") or "original"),
        "expanded_reranker_queries": expanded_rerank_queries,
        "reranker_score_coverage": score_coverage,
        "weighted_params": weighted_params,
        "base_retriever": getattr(base_retriever, "name", ""),
        "candidate_neighbor_window": args.candidate_neighbor_window,
        "candidate_max_n": args.candidate_max_n,
        "rerank_top_n": args.rerank_top_n,
        "result_top_k": args.result_top_k,
        "metadata_boost_enabled": bool(args.enable_metadata_boost),
        "metadata_weight": float(args.metadata_weight),
        "parent_context_enriched": bool(getattr(args, "enrich_parent_context", False)),
        "parent_context_chunks": sum(1 for chunk in chunks if chunk.get("parent_content")),
        "query_variants_enabled": bool(getattr(args, "enable_query_variants", False)),
        "query_variants_count": query_variant_count,
    }
    return per_query_candidates, runtime


def _scan(per_query_candidates: List[Dict]) -> List[Dict]:
    rows = [
        _evaluate_sorted(
            per_query_candidates,
            name="rerank_score",
            key_fn=lambda row: (row["rerank_score"], -row["candidate_rank"]),
        ),
        _evaluate_sorted(
            per_query_candidates,
            name="candidate_score",
            key_fn=lambda row: (row["pre_score"], -row["candidate_rank"]),
        ),
    ]

    for blend in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0):
        rows.append(
            _evaluate_sorted(
                per_query_candidates,
                name=f"z_rerank_plus_{blend:g}_candidate",
                key_fn=lambda row, blend=blend: (
                    row["rerank_z"] + blend * row["pre_z"],
                    -row["candidate_rank"],
                ),
            )
        )

    for candidate_weight in (0.0, 0.03, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3):
        for group_mode in ("doc", "source", "parent", "section"):
            for group_top_n in (1, 2, 3, 4):
                _attach_group_scores(
                    per_query_candidates,
                    candidate_weight=candidate_weight,
                    group_mode=group_mode,
                    group_top_n=group_top_n,
                    normalize_group=False,
                )
                for group_weight in (0.0, 0.25, 0.5, 0.75, 0.9, 1.1, 1.35, 1.6):
                    rows.append(
                        _evaluate_sorted(
                            per_query_candidates,
                            name=(
                                "z_group_"
                                f"cw{candidate_weight:g}_{group_mode}"
                                f"_top{group_top_n}_gw{group_weight:g}"
                            ),
                            key_fn=lambda row, group_weight=group_weight: (
                                row["fusion_base_score"]
                                + group_weight * row["fusion_group_score"],
                                -row["candidate_rank"],
                            ),
                        )
                    )

    for candidate_weight in (0.0, 0.05, 0.1, 0.15):
        for group_mode in ("doc", "source", "parent", "section"):
            for group_top_n in (1, 2, 3):
                _attach_group_scores(
                    per_query_candidates,
                    candidate_weight=candidate_weight,
                    group_mode=group_mode,
                    group_top_n=group_top_n,
                    normalize_group=True,
                )
                for group_weight in (0.25, 0.5, 0.75, 1.0, 1.25):
                    rows.append(
                        _evaluate_sorted(
                            per_query_candidates,
                            name=(
                                "z_groupnorm_"
                                f"cw{candidate_weight:g}_{group_mode}"
                                f"_top{group_top_n}_gw{group_weight:g}"
                            ),
                            key_fn=lambda row, group_weight=group_weight: (
                                row["fusion_base_score"]
                                + group_weight * row["fusion_group_score"],
                                -row["candidate_rank"],
                            ),
                        )
                    )

    for candidate_weight in (0.05, 0.1, 0.15):
        _attach_group_scores(
            per_query_candidates,
            candidate_weight=candidate_weight,
            group_mode="doc",
            group_top_n=2,
            normalize_group=False,
        )
        for group_weight in (0.5, 0.75, 0.9, 1.1):
            for doc_cap in (1, 2, 3, 4, 5):
                rows.append(
                    _evaluate_sorted(
                        per_query_candidates,
                        name=(
                            "z_group_doccap_"
                            f"cw{candidate_weight:g}_doc_top2"
                            f"_gw{group_weight:g}_cap{doc_cap}"
                        ),
                        key_fn=lambda row, group_weight=group_weight: (
                            row["fusion_base_score"]
                            + group_weight * row["fusion_group_score"],
                            -row["candidate_rank"],
                        ),
                        doc_cap=doc_cap,
                    )
                )

    for candidate_weight in (0.08, 0.1, 0.12, 0.15):
        _attach_group_scores(
            per_query_candidates,
            candidate_weight=candidate_weight,
            group_mode="doc",
            group_top_n=2,
            normalize_group=False,
        )
        for group_weight in (0.75, 0.9, 1.1):
            for metadata_weight in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8):
                rows.append(
                    _evaluate_sorted(
                        per_query_candidates,
                        name=(
                            "z_group_metadata_"
                            f"cw{candidate_weight:g}_doc_top2"
                            f"_gw{group_weight:g}_mw{metadata_weight:g}"
                        ),
                        key_fn=lambda row, group_weight=group_weight, metadata_weight=metadata_weight: (
                            row["fusion_base_score"]
                            + group_weight * row["fusion_group_score"]
                            + metadata_weight * row.get("metadata_z", 0.0),
                            -row["candidate_rank"],
                        ),
                    )
                )

    for k_value in (5, 10, 20, 60):
        for beta in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0):
            rows.append(
                _evaluate_sorted(
                    per_query_candidates,
                    name=f"rank_rrf_k{k_value}_beta_{beta:g}",
                    key_fn=lambda row, k_value=k_value, beta=beta: (
                        1.0 / (k_value + row["rerank_rank"])
                        + beta / (k_value + row["candidate_rank"]),
                        -row["candidate_rank"],
                    ),
                )
            )
            rows.append(
                _evaluate_sorted(
                    per_query_candidates,
                    name=f"source_rank_rrf_k{k_value}_beta_{beta:g}",
                    key_fn=lambda row, k_value=k_value, beta=beta: (
                        1.0 / (k_value + row["rerank_rank"])
                        + beta / (k_value + row["source_rank"]),
                        -row["candidate_rank"],
                    ),
                )
            )

    return sorted(rows, key=lambda item: item.get("ndcg@10", 0.0), reverse=True)


def _attach_group_scores(
    per_query_candidates: List[Dict],
    *,
    candidate_weight: float,
    group_mode: str,
    group_top_n: int,
    normalize_group: bool,
) -> None:
    group_key_name = f"group_{group_mode}_key"
    top_n = max(1, int(group_top_n))
    for item in per_query_candidates:
        candidates = item["candidates"]
        for row in candidates:
            row["fusion_base_score"] = (
                float(row.get("rerank_z", 0.0))
                + float(candidate_weight) * float(row.get("pre_z", 0.0))
            )
        grouped: Dict[object, List[float]] = defaultdict(list)
        for row in candidates:
            grouped[row.get(group_key_name)].append(float(row["fusion_base_score"]))
        group_values = {
            key: sum(sorted(values, reverse=True)[:top_n])
            for key, values in grouped.items()
        }
        if normalize_group and group_values:
            values = list(group_values.values())
            mean = statistics.mean(values)
            stdev = statistics.pstdev(values) or 1.0
            group_values = {
                key: (value - mean) / stdev
                for key, value in group_values.items()
            }
        for row in candidates:
            row["fusion_group_score"] = float(group_values.get(row.get(group_key_name), 0.0))


def _group_key(row: Dict, group_score_mode: str):
    if group_score_mode == "doc":
        return row.get("doc_id") or row.get("chunk_id")
    if group_score_mode == "source":
        # Corpus collection can split one physical source file into multiple
        # fragments, each with a different doc_id.  Treat those fragments as
        # one logical document without relying on query/qrel provenance.
        repo = str(row.get("repo_url") or "").strip()
        path = str(row.get("source_path") or "").strip()
        source_url = str(row.get("source_url") or "").strip()
        if repo and path:
            return (repo.rstrip("/"), path.lstrip("/"))
        if source_url:
            return source_url
        return row.get("doc_id") or row.get("chunk_id")
    if group_score_mode == "parent":
        parent_idx = row.get("parent_chunk_idx")
        metadata = row.get("metadata") or {}
        if parent_idx is None:
            parent_idx = metadata.get("parent_chunk_idx")
        return (row.get("doc_id") or row.get("chunk_id"), parent_idx)
    if group_score_mode == "section":
        section = (
            row.get("section_title_path")
            or (row.get("metadata") or {}).get("section_title_path")
            or row.get("section_heading")
            or ""
        )
        if isinstance(section, list):
            section = " > ".join(str(item) for item in section)
        return (row.get("doc_id") or row.get("chunk_id"), str(section))
    raise ValueError(f"unsupported group score mode: {group_score_mode}")


def _metadata_score(row: Dict) -> float:
    value = row.get("metadata_score")
    if value is None:
        value = (row.get("scores") or {}).get("metadata")
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-version", choices=["v2"], default="v2")
    parser.add_argument("--queries")
    parser.add_argument(
        "--weighted-results-dir",
        default="results/experiments/v2-3-candidate-acquisition",
    )
    parser.add_argument(
        "--rerank-score-cache",
        default="data/rerank_cache/v2/bge_reranker_v2_m3.jsonl",
    )
    parser.add_argument("--candidate-neighbor-window", type=int, default=3)
    parser.add_argument("--candidate-max-n", type=int, default=200)
    parser.add_argument("--rerank-top-n", type=int, default=50)
    parser.add_argument(
        "--rerank-input-mode",
        choices=["raw", "metadata_context"],
        default="metadata_context",
    )
    parser.add_argument("--rerank-input-neighbor-window", type=int, default=1)
    parser.add_argument("--reranker-batch-size", type=int, default=8)
    parser.add_argument(
        "--rerank-query-mode",
        choices=["original", "original_plus_variants"],
        default="original",
    )
    parser.add_argument("--result-top-k", type=int, default=10)
    parser.add_argument("--enable-metadata-boost", action="store_true")
    parser.add_argument("--metadata-weight", type=float, default=0.75)
    parser.add_argument(
        "--enrich-parent-context",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Derive parent/section metadata in memory without changing frozen chunk IDs.",
    )
    parser.add_argument(
        "--enable-query-variants",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--enable-query-routes", action="store_true")
    parser.add_argument("--max-query-variants", type=int, default=6)
    parser.add_argument("--query-variant-weight", type=float, default=0.6)
    parser.add_argument(
        "--fill-cache-misses",
        action="store_true",
        help="Score and persist missing reranker cache entries before scanning.",
    )
    parser.add_argument(
        "--allow-missing-rerank-scores",
        action="store_true",
        help="Diagnostic only: formal evaluation rejects sentinel scores by default.",
    )
    parser.add_argument("--output", default="results/experiments/v2-5-rerank-fusion-scan/scan.json")
    args = parser.parse_args()
    args.require_complete_rerank_scores = not args.allow_missing_rerank_scores

    root = Path(__file__).resolve().parent.parent
    config = load_config()
    per_query_candidates, runtime = _build_candidates(args, root, config)
    rows = _scan(per_query_candidates)
    output_path = resolve_project_path(root, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "runtime": runtime,
        "rows": [_round_metrics(row) for row in rows],
        "best": _round_metrics(rows[0]) if rows else {},
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Rerank fusion scan saved to {output_path}")
    for row in rows[:20]:
        print(
            f"{row['method']:<34} "
            f"NDCG@10={row.get('ndcg@10', 0.0):.6f} "
            f"Recall@10={row.get('recall@10', 0.0):.6f} "
            f"Hit@10={row.get('hit_rate@10', 0.0):.6f} "
            f"Hit@1={row.get('hit_rate@1', 0.0):.6f}"
        )


if __name__ == "__main__":
    main()
