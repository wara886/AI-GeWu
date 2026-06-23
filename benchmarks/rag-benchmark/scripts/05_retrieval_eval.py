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
    args = parser.parse_args()

    config = load_config()
    root = Path(__file__).resolve().parent.parent
    policy = get_policy(args.benchmark_version)
    chunks_path = root / "data/chunks/chunks.jsonl"
    queries_path = resolve_project_path(root, args.queries or policy.default_queries)
    index_dir = root / "data/indexes"
    results_dir = resolve_project_path(root, args.results_dir or policy.default_results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    validate_release(
        root,
        require_queries=True,
        benchmark_version=policy.version,
        queries_path=queries_path,
    )
    chunks = load_chunks(chunks_path, formal=True)
    queries = load_golden_queries(queries_path)
    validate_query_references(chunks, queries)

    from retrieval.bm25 import BM25Retriever
    from retrieval.eval.run_retrieval_eval import (
        run_retrieval_evaluation,
        run_weighted_rrf_grid,
    )

    mapping = {chunk["chunk_id"]: index for index, chunk in enumerate(chunks)}
    bm25_path = index_dir / "bm25.pkl"
    assert_artifact_current(bm25_path, chunks_path)
    bm25 = BM25Retriever.load(str(bm25_path), chunks, mapping)

    print("=" * 60)
    print("Step 5: Formal Retrieval Evaluation")
    print("=" * 60)
    print(f"Chunks: {len(chunks)}, queries: {len(queries)}")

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
        output_path = results_dir / f"retrieval_{name}.json"
        result = run_retrieval_evaluation(
            dense_retriever=dense,
            bm25_retriever=bm25,
            queries=queries,
            config=config,
            output_path=str(output_path),
        )
        write_artifact_manifest(
            output_path,
            chunks_path,
            artifact_type="retrieval-results",
            metadata={
                "benchmark_version": policy.version,
                "queries_sha256": file_sha256(queries_path),
                "model": name,
                "methods": ["dense", "bm25", "hybrid"],
            },
        )
        all_results[name] = result["summary"]

        grid_result = run_weighted_rrf_grid(
            dense_retriever=dense,
            bm25_retriever=bm25,
            queries=queries,
            config=config,
        )
        grid_path = results_dir / f"retrieval_{name}_weighted_rrf_grid.json"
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
            "artifact": grid_path.as_posix(),
            "best": grid_result["best"],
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
        if model in weighted_grid_results:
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
