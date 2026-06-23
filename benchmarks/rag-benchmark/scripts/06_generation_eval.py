#!/usr/bin/env python3
"""
Step 6: Generation evaluation with RAGAS.

Uses the best available retrieval configuration to:
  1. Retrieve relevant chunks for each Golden Query
  2. Generate answers with the LLM (Doubao-Seed-2.0-lite)
  3. Evaluate with RAGAS (Faithfulness, Context Precision, Context Recall by default)

Usage:
    python scripts/06_generation_eval.py

Output:
    results/generation_metrics.json — RAGAS evaluation scores
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

from config import load_config
from benchmark_data import load_chunks, load_golden_queries, validate_query_references
from benchmark_artifacts import assert_artifact_current
from benchmark_policy import get_policy, resolve_project_path
from corpus.pipeline import validate_release
from scripts.support.chat_model import (
    build_openai_client,
    choose_chat_model_name,
    resolve_chat_model_config,
)

def _load_retrieval_choice(results_dir: str) -> tuple[str, dict]:
    metrics_path = os.path.join(results_dir, "retrieval_metrics.json")
    if not os.path.exists(metrics_path):
        return "", {}
    with open(metrics_path, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    return str(metrics.get("best_overall") or ""), metrics


def _load_raw_generation(raw_path: str) -> tuple[list[dict], dict]:
    with open(raw_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        return list(payload.get("rows") or []), dict(payload.get("metadata") or {})
    return list(payload), {}


def _limit_items(items: list[dict], limit: int | None) -> tuple[list[dict], dict]:
    original_count = len(items)
    if not limit or limit <= 0 or limit >= original_count:
        return list(items), {
            "limited": False,
            "original_count": original_count,
            "used_count": original_count,
            "limit": limit or 0,
        }
    return list(items[:limit]), {
        "limited": True,
        "original_count": original_count,
        "used_count": limit,
        "limit": limit,
    }


def _write_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_skip_ragas_outputs(
    metrics_path: str | Path,
    status_path: str | Path,
    *,
    total_samples: int,
    judge_model: str,
    reason: str,
) -> None:
    metrics = {
        "skipped": True,
        "provisional": True,
        "reason": reason,
    }
    status = {
        "total_samples": total_samples,
        "metrics_requested": [],
        "external_errors": [],
        "valid_metric_count": 0,
        "judge_model": judge_model,
        "provisional": True,
        "skipped": True,
        "reason": reason,
    }
    _write_json(metrics_path, metrics)
    _write_json(status_path, status)


def _mark_sampled_outputs(
    metrics_path: str | Path,
    status_path: str | Path,
    sample_metadata: dict,
) -> None:
    if not sample_metadata.get("limited"):
        return
    for path in (Path(metrics_path), Path(status_path)):
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["provisional"] = True
        payload["sampled"] = True
        payload["sample"] = sample_metadata
        _write_json(path, payload)


def _answer_is_empty(result: dict, *, min_answer_chars: int = 20) -> bool:
    return len(str(result.get("answer") or "").strip()) <= min_answer_chars


def _generate_with_empty_retry(rag, query: str, *, min_answer_chars: int = 20) -> dict:
    result = rag.generate(query)
    retry_count = 0
    if _answer_is_empty(result, min_answer_chars=min_answer_chars):
        retry_count = 1
        result = rag.generate(query)
    result["generation_retry_count"] = retry_count
    if _answer_is_empty(result, min_answer_chars=min_answer_chars):
        result["generation_error"] = "empty_answer"
    return result


def get_best_available_retriever(
    config,
    chunks,
    chunk_id_to_idx,
    index_dir,
    results_dir,
    retriever_mode: str = "auto",
    reranker_name: str = "none",
    rerank_top_n: int = 50,
):
    """Try embedding models in priority order, fall back to BM25-only."""
    from rank_bm25 import BM25Okapi

    from retrieval.bm25 import BM25Retriever
    from retrieval.bm25_tokenizer import mixed_tokenize
    from retrieval.candidate_window import CandidateWindowRetriever
    from retrieval.hybrid import HybridRetriever

    best_overall, retrieval_metrics = _load_retrieval_choice(results_dir)
    if retriever_mode == "auto" and best_overall == "bm25-bm25":
        print("Retrieval metrics select BM25-only for generation")
        retriever_mode = "bm25"

    # Try enabled embedding models in order
    for name in ["bge", "m3e"]:
        model_cfg = config.embedding_models.get(name, {})
        if not model_cfg.get("enabled", False):
            continue
        if retriever_mode == "auto" and best_overall and not best_overall.startswith(f"{name}-"):
            continue

        index_path = os.path.join(index_dir, f"{name}.faiss")
        if os.path.exists(index_path):
            assert_artifact_current(index_path, os.path.join(
                os.path.dirname(index_dir), "chunks", "chunks.jsonl"
            ))
            print(f"Using {name} for dense retrieval")

            if model_cfg.get("isolate_process", False):
                from retrieval.embedders import IsolatedEmbedder
                embedder = IsolatedEmbedder(name, model_cfg)
            elif name == "bge":
                from retrieval.embedders import BGEEmbedder
                embedder = BGEEmbedder(
                    model_name=model_cfg.get("model_name", "BAAI/bge-m3"),
                    device=model_cfg.get("device", "auto"),
                    hf_mirror=model_cfg.get("hf_mirror", ""),
                )
            elif name == "m3e":
                from retrieval.embedders import M3EEmbedder
                embedder = M3EEmbedder(model_name=model_cfg.get("model_name", "moka-ai/m3e-large"))
            else:
                continue

            import faiss
            from retrieval.dense import DenseRetriever

            index = faiss.read_index(index_path)
            dense = DenseRetriever(index, embedder, chunks, chunk_id_to_idx)

            # Load BM25
            bm25_path = os.path.join(index_dir, "bm25.pkl")
            if os.path.exists(bm25_path):
                bm25_retriever = BM25Retriever.load(bm25_path, chunks, chunk_id_to_idx)
            else:
                tokenized_corpus = [mixed_tokenize(c["text"]) for c in chunks]
                bm25_index = BM25Okapi(tokenized_corpus)
                bm25_retriever = BM25Retriever(chunks, chunk_id_to_idx, bm25_index)

            selected_mode = retriever_mode
            if selected_mode == "auto":
                if best_overall.endswith("-dense"):
                    selected_mode = "dense"
                elif best_overall.endswith("-weighted_hybrid_doc_window_rerank"):
                    selected_mode = "weighted_hybrid_doc_window_rerank"
                elif best_overall.endswith("-weighted_hybrid_rerank"):
                    selected_mode = "weighted_hybrid_rerank"
                elif best_overall.endswith("-weighted_hybrid"):
                    selected_mode = "weighted_hybrid"
                elif best_overall.endswith("-hybrid"):
                    selected_mode = "hybrid"
                else:
                    selected_mode = "hybrid"

            if selected_mode == "dense":
                print(f"Retrieval metrics select {name} dense for generation")
                return dense
            if selected_mode == "bm25":
                print("Retriever mode selects BM25-only for generation")
                return bm25_retriever
            if selected_mode == "weighted_hybrid":
                best_grid = retrieval_metrics.get("weighted_rrf_grid", {}).get(name, {}).get("best", {})
                params = best_grid.get("params", {})
                print(f"Retrieval metrics select weighted Hybrid for generation: {params}")
                return HybridRetriever(
                    dense,
                    bm25_retriever,
                    rrf_constant_k=int(params.get("rrf_k", config.rrf_constant_k)),
                    top_k_fetch_multiplier=int(params.get("fetch_multiplier", config.rrf_fetch_multiplier)),
                    dense_weight=float(params.get("dense_weight", config.rrf_dense_weight)),
                    bm25_weight=float(params.get("bm25_weight", config.rrf_bm25_weight)),
                )
            if selected_mode in {"weighted_hybrid_rerank", "weighted_hybrid_doc_window_rerank"}:
                from retrieval.reranker import IsolatedReranker, RerankRetriever

                best_grid = retrieval_metrics.get("weighted_rrf_grid", {}).get(name, {}).get("best", {})
                params = best_grid.get("params", {})
                base = HybridRetriever(
                    dense,
                    bm25_retriever,
                    rrf_constant_k=int(params.get("rrf_k", config.rrf_constant_k)),
                    top_k_fetch_multiplier=int(params.get("fetch_multiplier", config.rrf_fetch_multiplier)),
                    dense_weight=float(params.get("dense_weight", config.rrf_dense_weight)),
                    bm25_weight=float(params.get("bm25_weight", config.rrf_bm25_weight)),
                )
                if selected_mode == "weighted_hybrid_doc_window_rerank":
                    candidate_cfg = retrieval_metrics.get("candidate_context", {})
                    base = CandidateWindowRetriever(
                        base,
                        chunks,
                        mode="doc_window",
                        neighbor_window=int(candidate_cfg.get("neighbor_window", 1)),
                        candidate_max_n=int(candidate_cfg.get("candidate_max_n", 100)),
                    )
                model_name = {
                    "none": "BAAI/bge-reranker-v2-m3",
                    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
                }.get(reranker_name, reranker_name)
                reranker_cfg = retrieval_metrics.get("reranker", {})
                if isinstance(reranker_cfg, dict):
                    cache_path = reranker_cfg.get("score_cache")
                    project_root = Path(index_dir).resolve().parents[1]
                    cache_path = str(project_root / cache_path) if cache_path else None
                else:
                    cache_path = None
                print(
                    "Retrieval metrics select reranked weighted Hybrid for generation: "
                    f"{params}, reranker={model_name}"
                )
                return RerankRetriever(
                    base,
                    IsolatedReranker(model_name=model_name),
                    candidate_top_k=rerank_top_n,
                    score_cache_path=cache_path,
                )
            return HybridRetriever(
                dense,
                bm25_retriever,
                rrf_constant_k=config.rrf_constant_k,
                top_k_fetch_multiplier=config.rrf_fetch_multiplier,
                dense_weight=config.rrf_dense_weight,
                bm25_weight=config.rrf_bm25_weight,
            )

    # Fallback: BM25 only
    print("No dense index found, falling back to BM25-only retrieval")
    bm25_path = os.path.join(index_dir, "bm25.pkl")
    if os.path.exists(bm25_path):
        return BM25Retriever.load(bm25_path, chunks, chunk_id_to_idx)
    else:
        tokenized_corpus = [mixed_tokenize(c["text"]) for c in chunks]
        bm25_index = BM25Okapi(tokenized_corpus)
        return BM25Retriever(chunks, chunk_id_to_idx, bm25_index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--queries")
    parser.add_argument("--results-dir")
    parser.add_argument("--chat-model", default=os.environ.get("RAG_BENCHMARK_CHAT_MODEL", ""))
    parser.add_argument("--ragas-embedding-model", default="bge")
    parser.add_argument("--ragas-only", action="store_true")
    parser.add_argument("--raw-input")
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--ragas-max-workers", type=int, default=2)
    parser.add_argument("--ragas-sample-size", type=int, default=0)
    parser.add_argument("--generation-limit", type=int, default=0)
    parser.add_argument("--rag-top-k", type=int, default=3)
    parser.add_argument(
        "--context-mode",
        choices=["topk", "doc_window"],
        default="topk",
    )
    parser.add_argument("--context-neighbor-window", type=int, default=1)
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument(
        "--reranker",
        choices=["none", "bge-reranker-v2-m3"],
        default="none",
    )
    parser.add_argument("--rerank-top-n", type=int, default=50)
    parser.add_argument(
        "--retriever-mode",
        choices=[
            "auto",
            "dense",
            "hybrid",
            "weighted_hybrid",
            "weighted_hybrid_rerank",
            "weighted_hybrid_doc_window_rerank",
            "bm25",
        ],
        default="auto",
    )
    parser.add_argument(
        "--ragas-metrics",
        default="faithfulness,context_precision,context_recall",
    )
    args = parser.parse_args()

    config = load_config()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root_path = Path(project_root)
    policy = get_policy(args.benchmark_version)
    chunks_path = os.path.join(project_root, "data", "chunks", "chunks.jsonl")
    queries_path = str(resolve_project_path(root_path, args.queries or policy.default_queries))
    index_dir = os.path.join(project_root, "data", "indexes")
    results_dir = str(resolve_project_path(root_path, args.results_dir or policy.default_results_dir))
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 60)
    print("Step 6: Generation Evaluation (RAGAS)")
    print("=" * 60)
    validate_release(
        project_root,
        require_queries=True,
        benchmark_version=policy.version,
        queries_path=queries_path,
    )

    # Validate
    if not os.path.exists(queries_path):
        raise SystemExit(f"Queries not found: {queries_path}")
    if not os.path.exists(chunks_path):
        raise SystemExit(f"Chunks not found: {chunks_path}")

    queries = load_golden_queries(queries_path)
    chunks = load_chunks(chunks_path, formal=True)
    validate_query_references(chunks, queries)
    queries, generation_limit_metadata = _limit_items(queries, args.generation_limit)
    print(f"Loaded {len(queries)} queries, {len(chunks)} chunks")
    if generation_limit_metadata["limited"]:
        print(
            "Generation query limit enabled: "
            f"{generation_limit_metadata['used_count']}/"
            f"{generation_limit_metadata['original_count']}"
        )

    from generation.ragas_eval import build_ragas_embeddings, run_ragas_evaluation

    chunk_id_to_idx = {}
    for idx, c in enumerate(chunks):
        chunk_id_to_idx[c["chunk_id"]] = idx

    # Chat model setup
    chat_model_name = choose_chat_model_name(config, args.chat_model)
    chat_cfg = resolve_chat_model_config(config.chat_models, chat_model_name)
    llm_client = build_openai_client(chat_cfg)
    print(f"Chat model: {chat_cfg.name} ({chat_cfg.model}) @ {chat_cfg.api_base}")

    raw_path = os.path.join(results_dir, "generation_raw.json")
    if args.ragas_only:
        raw_path = (
            str(resolve_project_path(root_path, args.raw_input))
            if args.raw_input
            else os.path.join(results_dir, "generation_raw.json")
        )
        if not os.path.exists(raw_path):
            raise SystemExit(f"Raw generation file not found: {raw_path}")
        rag_results, raw_metadata = _load_raw_generation(raw_path)
        print(f"Loaded raw outputs from {raw_path}")
    else:
        from generation.rag_pipeline import RAGPipeline

        # Retriever setup
        retriever = get_best_available_retriever(
            config,
            chunks,
            chunk_id_to_idx,
            index_dir,
            results_dir,
            retriever_mode=args.retriever_mode,
            reranker_name=args.reranker,
            rerank_top_n=args.rerank_top_n,
        )
        print(f"Retriever: {retriever.name}")

        # RAG pipeline
        rag = RAGPipeline(
            retriever=retriever,
            llm_client=llm_client,
            model=chat_cfg.model,
            api_base=chat_cfg.api_base,
            top_k=args.rag_top_k,
            chunks=chunks,
            context_mode=args.context_mode,
            neighbor_window=args.context_neighbor_window,
            max_context_chars=args.max_context_chars,
        )

        # Generate answers
        print("Running RAG generation...")
        rag_results = []
        for q in tqdm(queries, desc="Generating"):
            try:
                result = _generate_with_empty_retry(rag, q["query"])
                result["qid"] = q["qid"]
                result["ground_truth"] = q["reference_answer"]
                rag_results.append(result)
            except Exception as e:
                print(f"  Error on query {q['qid']}: {e}")

        if not rag_results:
            raise SystemExit("No generation results. Aborting.")

        empty_answer_count = sum(
            1 for item in rag_results if item.get("generation_error") == "empty_answer"
        )
        raw_metadata = {
            "schema_version": 2,
            "retriever": getattr(retriever, "name", ""),
            "rag_top_k": args.rag_top_k,
            "context_mode": args.context_mode,
            "context_neighbor_window": args.context_neighbor_window,
            "max_context_chars": args.max_context_chars,
            "empty_answer_count": empty_answer_count,
            "generation_limit": generation_limit_metadata,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump({"metadata": raw_metadata, "rows": rag_results}, f, ensure_ascii=False, indent=2)
        print(f"Raw outputs saved to {raw_path}")
        print(f"Empty answers after retry: {empty_answer_count}/{len(rag_results)}")

    output_path = os.path.join(results_dir, "generation_metrics.json")
    status_output_path = os.path.join(results_dir, "eval_status.json")
    if args.skip_ragas:
        _write_skip_ragas_outputs(
            output_path,
            status_output_path,
            total_samples=len(rag_results),
            judge_model=chat_cfg.model,
            reason="--skip-ragas",
        )
        print("\nRAGAS skipped by --skip-ragas; no judge LLM calls were made.")
        print(f"Skip status saved to {status_output_path}")
        return

    ragas_results, ragas_sample_metadata = _limit_items(
        rag_results,
        args.ragas_sample_size,
    )
    if ragas_sample_metadata["limited"]:
        print(
            "\nRAGAS sample limit enabled: "
            f"{ragas_sample_metadata['used_count']}/"
            f"{ragas_sample_metadata['original_count']} samples"
        )

    # RAGAS evaluation
    print("\nRunning RAGAS evaluation...")
    embedding_cfg = config.embedding_models.get(args.ragas_embedding_model)
    ragas_embeddings = build_ragas_embeddings(args.ragas_embedding_model, embedding_cfg) if embedding_cfg else None
    result = run_ragas_evaluation(
        ragas_results,
        output_path,
        llm_config=chat_cfg,
        embeddings=ragas_embeddings,
        max_workers=args.ragas_max_workers,
        status_output_path=status_output_path,
        metric_names=[
            item.strip()
            for item in args.ragas_metrics.split(",")
            if item.strip()
        ],
    )
    _mark_sampled_outputs(output_path, status_output_path, ragas_sample_metadata)
    print(f"\n✅ Generation evaluation complete.")


if __name__ == "__main__":
    main()
