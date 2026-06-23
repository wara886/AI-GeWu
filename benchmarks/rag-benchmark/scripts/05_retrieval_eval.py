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
            )
        if rewrites:
            rewrites_by_query[query_text] = rewrites
    return rewrites_by_query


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
    parser.add_argument("--reuse-weighted-grid", action="store_true")
    parser.add_argument("--enable-query-rewrite", action="store_true")
    parser.add_argument("--query-rewrite-cache")
    parser.add_argument("--rewrite-chat-model", default="mimo_flash")
    parser.add_argument("--max-query-rewrites", type=int, default=2)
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
        or f"data/query_rewrites/{policy.version}/mimo_rewrites.jsonl",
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
    if args.enable_query_rewrite:
        query_rewrites = _build_query_rewrite_map(
            queries=queries,
            cache_path=query_rewrite_cache,
            config=config,
            chat_model_name=args.rewrite_chat_model,
            max_rewrites=args.max_query_rewrites,
        )
        print(
            f"Query rewrite enabled: {len(query_rewrites)}/{len(queries)} queries, "
            f"cache={query_rewrite_cache}"
        )

    from retrieval.bm25 import BM25Retriever
    from retrieval.eval.run_retrieval_eval import (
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
            query_rewrites=query_rewrites,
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
                "query_rewrite_enabled": bool(query_rewrites),
                "query_rewrite_cache": _relative_to_root(root, query_rewrite_cache)
                if query_rewrites
                else None,
            },
        )
        all_results[name] = result["summary"]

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
        "reranker": args.reranker,
        "rerank_top_n": args.rerank_top_n if reranker is not None else None,
        "query_rewrite": {
            "enabled": bool(query_rewrites),
            "cache": _relative_to_root(root, query_rewrite_cache)
            if query_rewrites
            else None,
            "queries_with_rewrites": len(query_rewrites or {}),
            "max_query_rewrites": args.max_query_rewrites,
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
