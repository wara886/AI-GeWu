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
from benchmark_data import load_chunks, load_golden_queries
from benchmark_policy import get_policy, resolve_project_path
from config import load_config
from retrieval.bm25 import BM25Retriever
from retrieval.candidate_window import CandidateWindowRetriever
from retrieval.dense import DenseRetriever
from retrieval.eval.metrics import evaluate_retrieval, mean_metrics
from retrieval.hybrid import HybridRetriever
from retrieval.metadata_boost import MetadataFusionRetriever, MetadataKeywordRetriever
from retrieval.reranker import RerankScoreCache


RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_MAX_LENGTH = 512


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
    windowed = CandidateWindowRetriever(
        base_retriever,
        chunks,
        mode="doc_window",
        neighbor_window=args.candidate_neighbor_window,
        candidate_max_n=args.candidate_max_n,
    )

    cache = RerankScoreCache(
        resolve_project_path(root, args.rerank_score_cache),
        readonly=not bool(args.fill_cache_misses),
    )
    live_reranker = None
    if args.fill_cache_misses:
        from retrieval.reranker import IsolatedReranker

        live_reranker = IsolatedReranker(model_name=RERANKER_MODEL)
    per_query_candidates = []
    missing_scores = 0
    filled_scores = 0
    for query in queries:
        candidate_fetch_k = max(int(args.result_top_k), int(args.rerank_top_n))
        candidates = windowed.search(query["query"], top_k=candidate_fetch_k)
        enriched = []
        missing_pairs = []
        missing_indices = []
        for index, candidate in enumerate(candidates, start=1):
            score = cache.get(
                query["query"],
                str(candidate.get("chunk_id") or ""),
                RERANKER_MODEL,
                RERANKER_MAX_LENGTH,
                "",
            )
            if score is None:
                missing_scores += 1
            row = dict(candidate)
            row["candidate_rank"] = index
            row["source_rank"] = int(candidate.get("candidate_source_rank") or index)
            row["rerank_score"] = float(score) if score is not None else None
            row["pre_score"] = float(candidate.get("score", 0.0))
            row["metadata_score"] = _metadata_score(candidate)
            row["group_doc_key"] = _group_key(row, "doc")
            row["group_parent_key"] = _group_key(row, "parent")
            row["group_section_key"] = _group_key(row, "section")
            if score is None:
                missing_pairs.append(row)
                missing_indices.append(len(enriched))
            enriched.append(row)
        if missing_pairs and live_reranker is not None:
            live_scores = live_reranker.score(query["query"], missing_pairs)
            if len(live_scores) != len(missing_pairs):
                raise ValueError(
                    f"reranker returned {len(live_scores)} scores for "
                    f"{len(missing_pairs)} missing pairs"
                )
            for row_index, pair, live_score in zip(missing_indices, missing_pairs, live_scores):
                value = float(live_score)
                enriched[row_index]["rerank_score"] = value
                cache.put(
                    query["query"],
                    str(pair.get("chunk_id") or ""),
                    RERANKER_MODEL,
                    RERANKER_MAX_LENGTH,
                    value,
                    "",
                )
                filled_scores += 1
        for row in enriched:
            if row["rerank_score"] is None:
                row["rerank_score"] = -1000.0
        enriched.sort(key=lambda item: item["rerank_score"], reverse=True)
        for rank, row in enumerate(enriched, start=1):
            row["rerank_rank"] = rank
        _normalize(enriched, "rerank_score", "rerank_z")
        _normalize(enriched, "pre_score", "pre_z")
        _normalize(enriched, "metadata_score", "metadata_z")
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
    if live_reranker is not None:
        live_reranker.close()
    runtime = {
        "candidate_queries": len(per_query_candidates),
        "candidate_count": sum(len(item["candidates"]) for item in per_query_candidates),
        "missing_rerank_scores": missing_scores,
        "filled_rerank_scores": filled_scores,
        "cache": cache.stats(),
        "weighted_params": weighted_params,
        "base_retriever": getattr(base_retriever, "name", ""),
        "candidate_neighbor_window": args.candidate_neighbor_window,
        "candidate_max_n": args.candidate_max_n,
        "rerank_top_n": args.rerank_top_n,
        "result_top_k": args.result_top_k,
        "metadata_boost_enabled": bool(args.enable_metadata_boost),
        "metadata_weight": float(args.metadata_weight),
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
        for group_mode in ("doc", "parent", "section"):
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
        for group_mode in ("doc", "parent", "section"):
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
    parser.add_argument("--result-top-k", type=int, default=100)
    parser.add_argument("--enable-metadata-boost", action="store_true")
    parser.add_argument("--metadata-weight", type=float, default=0.75)
    parser.add_argument(
        "--fill-cache-misses",
        action="store_true",
        help="Score and persist missing reranker cache entries before scanning.",
    )
    parser.add_argument("--output", default="results/experiments/v2-5-rerank-fusion-scan/scan.json")
    args = parser.parse_args()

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
