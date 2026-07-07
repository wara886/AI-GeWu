#!/usr/bin/env python3
"""Step 5: evaluate BM25, Dense, and Hybrid on hash-bound formal data."""

from __future__ import annotations

import json
import os
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_artifacts import (
    artifact_is_current,
    assert_artifact_current,
    write_artifact_manifest,
)
from benchmark_data import (
    file_sha256,
    load_chunks,
    load_golden_queries,
    validate_query_references,
)
from benchmark_policy import get_policy, resolve_project_path
from config import load_config
from corpus.pipeline import validate_release


def _relative_to_root(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _build_query_rewrite_map(
    queries,
    cache_path: Path,
    config,
    chat_model_name: str,
    max_rewrites: int,
    force_empty: bool = False,
    cache_readonly: bool = False,
) -> dict[str, list[str]]:
    from scripts.support.query_rewrite import get_query_rewrites

    client = None
    model = ""
    rewrites_by_query: dict[str, list[str]] = {}
    for query in queries:
        qid = query["qid"]
        query_text = query["query"]
        try:
            rewrites = get_query_rewrites(
                qid,
                query_text,
                cache_path,
                client=client,
                model=model,
                max_rewrites=max_rewrites,
                force_empty=force_empty,
                cache_readonly=cache_readonly,
            )
        except RuntimeError:
            if client is None:
                from scripts.support.chat_model import (
                    build_openai_client,
                    resolve_chat_model_config,
                )

                chat_cfg = resolve_chat_model_config(config.chat_models, chat_model_name)
                client = build_openai_client(chat_cfg)
                model = chat_cfg.model
            rewrites = get_query_rewrites(
                qid,
                query_text,
                cache_path,
                client=client,
                model=model,
                max_rewrites=max_rewrites,
                force_empty=force_empty,
                cache_readonly=cache_readonly,
            )
        if rewrites:
            rewrites_by_query[query_text] = rewrites
    return rewrites_by_query


def _build_query_variant_map(
    queries,
    max_variants: int,
    enable_routes: bool = False,
) -> dict[str, list[str]]:
    from retrieval.query_variants import build_query_variant_map

    return build_query_variant_map(
        queries,
        max_variants=max_variants,
        enable_routes=enable_routes,
    )


def _merge_query_expansions(*maps: dict[str, list[str]] | None) -> dict[str, list[str]]:
    from retrieval.query_variants import merge_query_expansions

    return merge_query_expansions(*maps)


def _summarize_query_rewrite_cache(cache_path: Path) -> dict:
    if not cache_path.exists():
        return {"total_rows": 0, "unique_queries": 0, "status_counts": {}, "non_empty": 0}
    rows = []
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    latest = {}
    for row in rows:
        latest[(row.get("qid"), row.get("query"))] = row
    status_counts = Counter(
        str(row.get("status") or ("ok" if row.get("rewrites") else "empty"))
        for row in latest.values()
    )
    return {
        "total_rows": len(rows),
        "unique_queries": len(latest),
        "status_counts": dict(status_counts),
        "non_empty": sum(1 for row in latest.values() if row.get("rewrites")),
    }


def _limit_rewrite_queries(queries, limit: int):
    if not limit or int(limit) <= 0:
        return list(queries)
    return list(queries)[:int(limit)]


def _parse_float_list(value: str) -> list[float] | None:
    if not value:
        return None
    values = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    return values or None


def _parse_int_list(value: str) -> list[int] | None:
    if not value:
        return None
    values = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item))
    return values or None


def _rewrite_only_summary(
    *,
    queries_total: int,
    queries_attempted: int,
    rewrites_by_query: dict[str, list[str]],
    cache_summary: dict,
    limit: int,
) -> dict:
    queries_with_rewrites = len(rewrites_by_query)
    non_empty_rate = (
        queries_with_rewrites / queries_attempted
        if queries_attempted
        else 0.0
    )
    return {
        "schema_version": 1,
        "queries_total": int(queries_total),
        "queries_attempted": int(queries_attempted),
        "queries_with_rewrites": int(queries_with_rewrites),
        "non_empty_rate": non_empty_rate,
        "limit": int(limit or 0),
        "smoke_passed": non_empty_rate >= 0.9 if queries_attempted else False,
        "cache_summary": cache_summary,
    }


def _embedder(name: str, cfg: dict):
    if cfg.get("isolate_process", False) and name in {"bge", "m3e"}:
        from retrieval.embedders import IsolatedEmbedder

        return IsolatedEmbedder(name, cfg)
    if name == "bge":
        from retrieval.embedders import BGEEmbedder

        return BGEEmbedder(
            model_name=cfg.get("model_name", "BAAI/bge-m3"),
            device=cfg.get("device", "auto"),
            hf_mirror=cfg.get("hf_mirror", ""),
        )
    if name == "m3e":
        from retrieval.embedders import M3EEmbedder

        return M3EEmbedder(model_name=cfg.get("model_name", "moka-ai/m3e-large"))
    if name == "doubao":
        from retrieval.embedders import DoubaoEmbedder

        return DoubaoEmbedder(
            api_base=cfg.get("api_base", ""),
            api_key=cfg.get("api_key", "") or os.environ.get("ARK_API_KEY", ""),
            endpoint_id=cfg.get("endpoint_id", ""),
            dimension=cfg.get("dimension", 2048),
        )
    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--queries")
    parser.add_argument("--results-dir")
    parser.add_argument(
        "--reranker",
        choices=["none", "bge-reranker-v2-m3"],
        default="none",
    )
    parser.add_argument("--rerank-top-n", type=int, default=50)
    parser.add_argument(
        "--rerank-input-mode",
        choices=["raw", "metadata_context"],
        default="raw",
    )
    parser.add_argument("--rerank-score-cache")
    parser.add_argument("--rerank-cache-readonly", action="store_true")
    parser.add_argument(
        "--rerank-final-score-mode",
        choices=["rerank", "rerank_candidate_z", "rerank_candidate_group_z"],
        default="rerank",
    )
    parser.add_argument("--rerank-candidate-score-weight", type=float, default=0.0)
    parser.add_argument(
        "--rerank-group-score-mode",
        choices=["doc", "parent", "section"],
        default="doc",
    )
    parser.add_argument("--rerank-group-score-weight", type=float, default=0.0)
    parser.add_argument("--rerank-group-score-top-n", type=int, default=2)
    parser.add_argument("--rerank-metadata-score-weight", type=float, default=0.0)
    parser.add_argument(
        "--rerank-metadata-score-weights",
        default="",
        help="Comma-separated metadata-score fusion weights for --candidate-grid.",
    )
    parser.add_argument(
        "--rerank-group-score-weights",
        default="",
        help="Comma-separated group fusion weights for --candidate-grid.",
    )
    parser.add_argument(
        "--rerank-group-score-top-ns",
        default="",
        help="Comma-separated group aggregate topN values for --candidate-grid.",
    )
    parser.add_argument(
        "--rerank-candidate-score-weights",
        default="",
        help="Comma-separated fusion weights for --candidate-grid.",
    )
    parser.add_argument("--reuse-weighted-grid", action="store_true")
    parser.add_argument("--candidate-grid", action="store_true")
    parser.add_argument("--enable-query-rewrite", action="store_true")
    parser.add_argument("--enable-query-variants", action="store_true")
    parser.add_argument("--enable-query-routes", action="store_true")
    parser.add_argument("--enable-metadata-boost", action="store_true")
    parser.add_argument("--metadata-boost-weight", type=float, default=0.6)
    parser.add_argument(
        "--metadata-boost-weights",
        default="",
        help="Comma-separated metadata fusion weights for --candidate-grid.",
    )
    parser.add_argument("--rewrite-only", action="store_true")
    parser.add_argument("--query-rewrite-cache")
    parser.add_argument("--query-rewrite-limit", type=int, default=0)
    parser.add_argument("--query-rewrite-cache-readonly", action="store_true")
    parser.add_argument("--force-rewrite-empty", action="store_true")
    parser.add_argument("--rewrite-chat-model", default="mimo_flash")
    parser.add_argument("--max-query-rewrites", type=int, default=2)
    parser.add_argument("--max-query-variants", type=int, default=3)
    parser.add_argument("--rewrite-original-weight", type=float, default=1.0)
    parser.add_argument("--rewrite-expansion-weight", type=float, default=1.0)
    parser.add_argument(
        "--candidate-context-mode",
        choices=["topk", "doc_window"],
        default="topk",
    )
    parser.add_argument("--candidate-neighbor-window", type=int, default=1)
    parser.add_argument("--candidate-max-n", type=int, default=100)
    parser.add_argument(
        "--candidate-grid-neighbor-windows",
        default="",
        help="Comma-separated neighbor windows for --candidate-grid.",
    )
    parser.add_argument(
        "--candidate-grid-max-ns",
        default="",
        help="Comma-separated candidate max values for --candidate-grid.",
    )
    parser.add_argument(
        "--candidate-grid-rerank-top-ns",
        default="",
        help="Comma-separated rerank topN values for --candidate-grid.",
    )
    args = parser.parse_args()

    config = load_config()
    root = Path(__file__).resolve().parent.parent
    policy = get_policy(args.benchmark_version)
    chunks_path = root / "data/chunks/chunks.jsonl"
    queries_path = resolve_project_path(root, args.queries or policy.default_queries)
    index_dir = root / "data/indexes"
    results_dir = resolve_project_path(root, args.results_dir or policy.default_results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    query_rewrite_cache = resolve_project_path(
        root,
        args.query_rewrite_cache
        or f"data/query_rewrites/{policy.version}/mimo_rewrites_v2_3.jsonl",
    )
    rerank_score_cache = (
        resolve_project_path(root, args.rerank_score_cache)
        if args.rerank_score_cache
        else None
    )
    rerank_candidate_score_weights = _parse_float_list(
        args.rerank_candidate_score_weights
    )
    rerank_group_score_weights = _parse_float_list(args.rerank_group_score_weights)
    rerank_group_score_top_ns = _parse_int_list(args.rerank_group_score_top_ns)
    rerank_metadata_score_weights = _parse_float_list(
        args.rerank_metadata_score_weights
    )
    metadata_boost_weights = _parse_float_list(args.metadata_boost_weights)
    candidate_grid_neighbor_windows = (
        _parse_int_list(args.candidate_grid_neighbor_windows) or [1, 2, 3]
    )
    candidate_grid_max_ns = _parse_int_list(args.candidate_grid_max_ns) or [100, 150, 200]
    candidate_grid_rerank_top_ns = (
        _parse_int_list(args.candidate_grid_rerank_top_ns) or [50, 75, 100]
    )

    validate_release(
        root,
        require_queries=True,
        benchmark_version=policy.version,
        queries_path=queries_path,
    )
    chunks = load_chunks(chunks_path, formal=True)
    queries = load_golden_queries(queries_path)
    validate_query_references(chunks, queries)
    query_rewrites = None
    query_variants = None
    query_expansions = None
    if args.enable_query_rewrite or args.rewrite_only:
        rewrite_queries = _limit_rewrite_queries(queries, args.query_rewrite_limit)
        query_rewrites = _build_query_rewrite_map(
            queries=rewrite_queries,
            cache_path=query_rewrite_cache,
            config=config,
            chat_model_name=args.rewrite_chat_model,
            max_rewrites=args.max_query_rewrites,
            force_empty=args.force_rewrite_empty,
            cache_readonly=args.query_rewrite_cache_readonly,
        )
        rewrite_summary = _summarize_query_rewrite_cache(query_rewrite_cache)
        print(
            f"Query rewrite enabled: {len(query_rewrites)}/{len(rewrite_queries)} queries, "
            f"cache={query_rewrite_cache}, status={rewrite_summary.get('status_counts')}"
        )
        if args.rewrite_only:
            summary = _rewrite_only_summary(
                queries_total=len(queries),
                queries_attempted=len(rewrite_queries),
                rewrites_by_query=query_rewrites,
                cache_summary=rewrite_summary,
                limit=args.query_rewrite_limit,
            )
            summary_path = results_dir / "query_rewrite_summary.json"
            summary_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Rewrite-only summary saved to {summary_path}")
            print(
                "Rewrite smoke "
                + ("passed" if summary["smoke_passed"] else "failed")
                + f": non_empty_rate={summary['non_empty_rate']:.2%}"
            )
            return
    else:
        rewrite_summary = None

    if args.enable_query_variants:
        query_variants = _build_query_variant_map(
            queries=queries,
            max_variants=args.max_query_variants,
            enable_routes=args.enable_query_routes,
        )
        print(
            f"Query variants enabled: {len(query_variants)}/{len(queries)} queries, "
            f"max={args.max_query_variants}, routes={args.enable_query_routes}"
        )

    query_expansions = _merge_query_expansions(query_rewrites, query_variants)

    from retrieval.bm25 import BM25Retriever
    from retrieval.eval.run_retrieval_eval import (
        run_candidate_grid,
        run_retrieval_evaluation,
        run_weighted_rrf_grid,
    )
    from retrieval.reranker import IsolatedReranker

    mapping = {chunk["chunk_id"]: index for index, chunk in enumerate(chunks)}
    bm25_path = index_dir / "bm25.pkl"
    assert_artifact_current(bm25_path, chunks_path)
    bm25 = BM25Retriever.load(str(bm25_path), chunks, mapping)

    print("=" * 60)
    print("Step 5: Formal Retrieval Evaluation")
    print("=" * 60)
    print(f"Chunks: {len(chunks)}, queries: {len(queries)}")

    reranker = None
    if args.reranker != "none":
        reranker_model = {
            "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
        }[args.reranker]
        reranker = IsolatedReranker(model_name=reranker_model)
        print(f"Reranker enabled: {reranker_model}, candidates={args.rerank_top_n}")
        if rerank_score_cache:
            print(
                f"Reranker score cache: {rerank_score_cache} "
                f"(readonly={args.rerank_cache_readonly})"
            )

    all_results = {}
    weighted_grid_results = {}
    bm25_output = results_dir / "retrieval_bm25.json"
    bm25_result = run_retrieval_evaluation(
        dense_retriever=None,
        bm25_retriever=bm25,
        queries=queries,
        config=config,
        output_path=str(bm25_output),
    )
    write_artifact_manifest(
        bm25_output,
        chunks_path,
        artifact_type="retrieval-results",
        metadata={
            "benchmark_version": policy.version,
            "queries_sha256": file_sha256(queries_path),
            "methods": ["bm25"],
        },
    )
    all_results["bm25"] = bm25_result["summary"]["bm25"]

    for name, cfg in config.embedding_models.items():
        index_path = index_dir / f"{name}.faiss"
        if not artifact_is_current(index_path, chunks_path):
            print(f"Skipping {name}: index is missing or stale")
            continue
        embedder = _embedder(name, cfg)
        import faiss

        from retrieval.dense import DenseRetriever

        dense = DenseRetriever(
            faiss.read_index(str(index_path)),
            embedder,
            chunks,
            mapping,
        )

        grid_path = results_dir / f"retrieval_{name}_weighted_rrf_grid.json"
        if args.reuse_weighted_grid and grid_path.exists():
            print(f"Reusing weighted RRF grid: {grid_path}")
            grid_result = json.loads(grid_path.read_text(encoding="utf-8"))
        else:
            grid_result = run_weighted_rrf_grid(
                dense_retriever=dense,
                bm25_retriever=bm25,
                queries=queries,
                config=config,
            )
            grid_path.write_text(
                json.dumps(grid_result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            write_artifact_manifest(
                grid_path,
                chunks_path,
                artifact_type="retrieval-weighted-rrf-grid",
                metadata={
                    "benchmark_version": policy.version,
                    "queries_sha256": file_sha256(queries_path),
                    "model": name,
                    "method": "weighted_rrf_grid",
                },
            )
        weighted_grid_results[name] = {
            "artifact": _relative_to_root(root, grid_path),
            "best": grid_result["best"],
        }
        best_weighted_params = (
            grid_result.get("best", {}).get("params")
            if grid_result.get("best")
            else None
        )

        output_path = results_dir / f"retrieval_{name}.json"
        result = run_retrieval_evaluation(
            dense_retriever=dense,
            bm25_retriever=bm25,
            queries=queries,
            config=config,
            output_path=str(output_path),
            weighted_hybrid_params=best_weighted_params,
            reranker=reranker,
            rerank_top_n=args.rerank_top_n,
            rerank_input_mode=args.rerank_input_mode,
            rerank_score_cache=str(rerank_score_cache) if rerank_score_cache else None,
            rerank_cache_readonly=args.rerank_cache_readonly,
            query_rewrites=query_expansions,
            candidate_context_mode=args.candidate_context_mode,
            candidate_neighbor_window=args.candidate_neighbor_window,
            candidate_max_n=args.candidate_max_n,
            enable_metadata_boost=args.enable_metadata_boost,
            metadata_weight=args.metadata_boost_weight,
            rerank_final_score_mode=args.rerank_final_score_mode,
            rerank_candidate_score_weight=args.rerank_candidate_score_weight,
            rerank_group_score_mode=args.rerank_group_score_mode,
            rerank_group_score_weight=args.rerank_group_score_weight,
            rerank_group_score_top_n=args.rerank_group_score_top_n,
            rerank_metadata_score_weight=args.rerank_metadata_score_weight,
            rewrite_original_weight=args.rewrite_original_weight,
            rewrite_expansion_weight=args.rewrite_expansion_weight,
        )
        write_artifact_manifest(
            output_path,
            chunks_path,
            artifact_type="retrieval-results",
            metadata={
                "benchmark_version": policy.version,
                "queries_sha256": file_sha256(queries_path),
                "model": name,
                "methods": sorted(result["summary"].keys()),
                "reranker": args.reranker,
                "rerank_top_n": args.rerank_top_n if reranker is not None else None,
                "rerank_input_mode": args.rerank_input_mode,
                "rerank_final_score_mode": args.rerank_final_score_mode,
                "rerank_candidate_score_weight": args.rerank_candidate_score_weight,
                "rerank_group_score_mode": args.rerank_group_score_mode,
                "rerank_group_score_weight": args.rerank_group_score_weight,
                "rerank_group_score_top_n": args.rerank_group_score_top_n,
                "rerank_metadata_score_weight": args.rerank_metadata_score_weight,
                "rerank_score_cache": _relative_to_root(root, rerank_score_cache)
                if rerank_score_cache
                else None,
                "rerank_cache_readonly": args.rerank_cache_readonly,
                "query_rewrite_enabled": bool(query_rewrites),
                "query_rewrite_cache": _relative_to_root(root, query_rewrite_cache)
                if query_rewrites
                else None,
                "query_variants_enabled": bool(query_variants),
                "query_variants_count": len(query_variants or {}),
                "query_routes_enabled": bool(args.enable_query_routes),
                "query_expansions_count": len(query_expansions or {}),
                "rewrite_original_weight": args.rewrite_original_weight,
                "rewrite_expansion_weight": args.rewrite_expansion_weight,
                "candidate_context_mode": args.candidate_context_mode,
                "candidate_neighbor_window": args.candidate_neighbor_window,
                "candidate_max_n": args.candidate_max_n,
                "metadata_boost_enabled": bool(args.enable_metadata_boost),
                "metadata_boost_weight": args.metadata_boost_weight,
            },
        )
        all_results[name] = result["summary"]

        candidate_grid_result = None
        if args.candidate_grid and reranker is not None and best_weighted_params:
            candidate_grid_path = results_dir / f"retrieval_{name}_candidate_grid.json"
            candidate_grid_result = run_candidate_grid(
                dense_retriever=dense,
                bm25_retriever=bm25,
                queries=queries,
                config=config,
                weighted_hybrid_params=best_weighted_params,
                reranker=reranker,
                neighbor_windows=candidate_grid_neighbor_windows,
                candidate_max_ns=candidate_grid_max_ns,
                rerank_top_ns=candidate_grid_rerank_top_ns,
                rerank_score_cache=str(rerank_score_cache) if rerank_score_cache else None,
                rerank_cache_readonly=args.rerank_cache_readonly,
                rerank_input_mode=args.rerank_input_mode,
                rerank_final_score_mode=args.rerank_final_score_mode,
                rerank_candidate_score_weight=args.rerank_candidate_score_weight,
                rerank_candidate_score_weights=rerank_candidate_score_weights,
                rerank_group_score_mode=args.rerank_group_score_mode,
                rerank_group_score_weight=args.rerank_group_score_weight,
                rerank_group_score_weights=rerank_group_score_weights,
                rerank_group_score_top_n=args.rerank_group_score_top_n,
                rerank_group_score_top_ns=rerank_group_score_top_ns,
                rerank_metadata_score_weight=args.rerank_metadata_score_weight,
                rerank_metadata_score_weights=rerank_metadata_score_weights,
                enable_metadata_boost=args.enable_metadata_boost,
                metadata_weight=args.metadata_boost_weight,
                metadata_weights=metadata_boost_weights,
            )
            candidate_grid_path.write_text(
                json.dumps(candidate_grid_result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            write_artifact_manifest(
                candidate_grid_path,
                chunks_path,
                artifact_type="retrieval-candidate-grid",
                metadata={
                    "benchmark_version": policy.version,
                    "queries_sha256": file_sha256(queries_path),
                    "model": name,
                    "reranker": args.reranker,
                    "rerank_input_mode": args.rerank_input_mode,
                    "rerank_final_score_mode": args.rerank_final_score_mode,
                    "rerank_candidate_score_weight": args.rerank_candidate_score_weight,
                    "rerank_candidate_score_weights": rerank_candidate_score_weights,
                    "rerank_group_score_mode": args.rerank_group_score_mode,
                    "rerank_group_score_weight": args.rerank_group_score_weight,
                    "rerank_group_score_weights": rerank_group_score_weights,
                    "rerank_group_score_top_n": args.rerank_group_score_top_n,
                    "rerank_group_score_top_ns": rerank_group_score_top_ns,
                    "rerank_metadata_score_weight": args.rerank_metadata_score_weight,
                    "rerank_metadata_score_weights": rerank_metadata_score_weights,
                    "metadata_boost_enabled": bool(args.enable_metadata_boost),
                    "metadata_boost_weight": args.metadata_boost_weight,
                    "metadata_boost_weights": metadata_boost_weights,
                    "neighbor_windows": candidate_grid_neighbor_windows,
                    "candidate_max_ns": candidate_grid_max_ns,
                    "rerank_top_ns": candidate_grid_rerank_top_ns,
                },
            )
            if candidate_grid_result.get("best"):
                all_results[name]["candidate_grid_best"] = candidate_grid_result["best"]["summary"]
            weighted_grid_results[name]["candidate_grid"] = {
                "artifact": _relative_to_root(root, candidate_grid_path),
                "best": candidate_grid_result.get("best"),
            }

    best = ("", 0.0)
    rows = []
    for model, methods in all_results.items():
        if model == "bm25":
            methods = {"bm25": methods}
        for method, metrics in methods.items():
            ndcg = float(metrics.get("ndcg@10", 0.0))
            rows.append((model, method, ndcg))
            if ndcg > best[1]:
                best = (f"{model}-{method}", ndcg)
        if model in weighted_grid_results and "weighted_hybrid" not in methods:
            grid_best = weighted_grid_results[model]["best"]
            if grid_best:
                ndcg = float(grid_best["summary"].get("ndcg@10", 0.0))
                method = "weighted_hybrid"
                rows.append((model, method, ndcg))
                if ndcg > best[1]:
                    best = (f"{model}-{method}", ndcg)

    combined = {
        "schema_version": 1,
        "benchmark_version": policy.version,
        "chunks_sha256": file_sha256(chunks_path),
        "queries_sha256": file_sha256(queries_path),
        "query_set": {
            "queries": len(queries),
            "reviewed_queries": sum(1 for query in queries if query.get("reviewed")),
            "avg_relevant_chunks_per_query": sum(
                len(query.get("relevant_chunks", {})) for query in queries
            )
            / len(queries),
            "query_types": dict(Counter(query.get("query_type", "") for query in queries)),
            "query_origins": dict(
                Counter(
                    query.get("metadata", {}).get("query_origin", "")
                    for query in queries
                )
            ),
        },
        "best_overall": best[0],
        "best_ndcg10": best[1],
        "per_model": all_results,
        "weighted_rrf_grid": weighted_grid_results,
        "reranker": {
            "name": args.reranker,
            "rerank_top_n": args.rerank_top_n if reranker is not None else None,
            "rerank_input_mode": args.rerank_input_mode,
            "rerank_final_score_mode": args.rerank_final_score_mode,
            "rerank_candidate_score_weight": args.rerank_candidate_score_weight,
            "rerank_group_score_mode": args.rerank_group_score_mode,
            "rerank_group_score_weight": args.rerank_group_score_weight,
            "rerank_group_score_top_n": args.rerank_group_score_top_n,
            "rerank_metadata_score_weight": args.rerank_metadata_score_weight,
            "score_cache": _relative_to_root(root, rerank_score_cache)
            if rerank_score_cache
            else None,
            "cache_readonly": args.rerank_cache_readonly,
        },
        "candidate_context": {
            "mode": args.candidate_context_mode,
            "neighbor_window": args.candidate_neighbor_window,
            "candidate_max_n": args.candidate_max_n,
        },
        "query_rewrite": {
            "enabled": bool(args.enable_query_rewrite),
            "cache": _relative_to_root(root, query_rewrite_cache)
            if args.enable_query_rewrite
            else None,
            "queries_with_rewrites": len(query_rewrites or {}),
            "max_query_rewrites": args.max_query_rewrites,
            "force_empty": args.force_rewrite_empty,
            "cache_readonly": args.query_rewrite_cache_readonly,
            "cache_summary": rewrite_summary,
            "original_weight": args.rewrite_original_weight,
            "expansion_weight": args.rewrite_expansion_weight,
        },
        "query_variants": {
            "enabled": bool(args.enable_query_variants),
            "queries_with_variants": len(query_variants or {}),
            "max_query_variants": args.max_query_variants,
            "routes_enabled": bool(args.enable_query_routes),
            "query_expansions_count": len(query_expansions or {}),
        },
        "candidate_grid": {
            "enabled": bool(args.candidate_grid),
            "neighbor_windows": candidate_grid_neighbor_windows,
            "candidate_max_ns": candidate_grid_max_ns,
            "rerank_top_ns": candidate_grid_rerank_top_ns,
            "rerank_candidate_score_weights": rerank_candidate_score_weights,
            "rerank_group_score_weights": rerank_group_score_weights,
            "rerank_group_score_top_ns": rerank_group_score_top_ns,
            "rerank_metadata_score_weights": rerank_metadata_score_weights,
            "metadata_boost_weights": metadata_boost_weights,
        },
        "metadata_boost": {
            "enabled": bool(args.enable_metadata_boost),
            "weight": args.metadata_boost_weight,
        },
    }
    combined_path = results_dir / "retrieval_metrics.json"
    combined_path.write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_artifact_manifest(
        combined_path,
        chunks_path,
        artifact_type="retrieval-summary",
        metadata={
            "benchmark_version": policy.version,
            "queries_sha256": file_sha256(queries_path),
        },
    )
    print("Model/method NDCG@10:")
    for model, method, ndcg in rows:
        print(f"  {model:<12} {method:<8} {ndcg:.4f}")
    print(f"Best: {best[0]} ({best[1]:.4f})")


if __name__ == "__main__":
    main()
