#!/usr/bin/env python3
"""Train a leakage-safe learned ranker on cached v2.19 candidate features.

The 150-query benchmark is split deterministically by query type and origin.
Only train/validation are used to select the model.  The final partition is
evaluated exactly once after selection and emits four actionable diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark_data import load_golden_queries  # noqa: E402
from benchmark_policy import get_policy, resolve_project_path  # noqa: E402
from config import load_config  # noqa: E402
from retrieval.eval.metrics import evaluate_retrieval, mean_metrics  # noqa: E402


FEATURE_NAMES = [
    "rerank_z", "candidate_z", "metadata_z", "rerank_raw",
    "rerank_reciprocal", "candidate_reciprocal", "source_reciprocal",
    "metadata_raw", "is_direct_retrieval", "neighbor_distance",
    "source_rerank_z", "source_rerank_raw", "source_candidate_z", "rerank_score_missing",
    "variant_z", "variant_raw", "variant_reciprocal", "variant_match_count",
    "source_variant_z", "source_variant_raw",
    "doc_group_max", "doc_group_top2", "doc_group_count", "doc_group_mean",
    "source_group_max", "source_group_top2", "source_group_count", "source_group_mean",
    "parent_group_max", "parent_group_top2", "parent_group_count", "parent_group_mean",
    "section_group_max", "section_group_top2", "section_group_count", "section_group_mean",
    "query_title_overlap_ratio", "query_text_overlap_ratio",
    "query_title_overlap_count", "query_text_overlap_count",
    "title_token_count", "text_token_count",
]
BENCHMARK_VERSION = "v2.20"


def _load_scan_module():
    path = ROOT / "scripts" / "09_rerank_fusion_scan.py"
    spec = importlib.util.spec_from_file_location("rag_scan09", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def deterministic_split(queries: Iterable[Dict[str, Any]], seed: str = "rag-v220") -> Dict[str, str]:
    strata: Dict[tuple[str, str], List[str]] = defaultdict(list)
    for query in queries:
        metadata = query.get("metadata") or {}
        strata[(str(query.get("query_type") or ""), str(metadata.get("query_origin") or ""))].append(str(query["qid"]))
    split: Dict[str, str] = {}
    for qids in strata.values():
        ordered = sorted(qids, key=lambda qid: hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest())
        train_end = round(len(ordered) * 0.6)
        validation_end = train_end + round(len(ordered) * 0.2)
        for qid in ordered[:train_end]:
            split[qid] = "train"
        for qid in ordered[train_end:validation_end]:
            split[qid] = "validation"
        for qid in ordered[validation_end:]:
            split[qid] = "final"
    return split


def _tokens(value: Any) -> set[str]:
    return set(re.findall(r"[a-z][a-z0-9_.-]{2,}|[\u4e00-\u9fff]{2,6}", str(value or "").lower()))


def _position(chunk_id: Any) -> int:
    match = re.search(r"_(\d+)$", str(chunk_id or ""))
    return int(match.group(1)) if match else 0


def _group_stats(candidates: List[Dict[str, Any]], key: str) -> Dict[Any, tuple[float, float, int, float]]:
    grouped: Dict[Any, List[float]] = defaultdict(list)
    for row in candidates:
        grouped[row.get(key)].append(float(row.get("rerank_z") or 0.0) + 0.1 * float(row.get("pre_z") or 0.0))
    return {
        group: (max(values), sum(sorted(values, reverse=True)[:2]), len(values), sum(values) / len(values))
        for group, values in grouped.items()
    }


def candidate_features(query: str, candidates: List[Dict[str, Any]]) -> np.ndarray:
    query_tokens = _tokens(query)
    candidates_by_id = {str(row.get("chunk_id")): row for row in candidates}
    groups = {
        key: _group_stats(candidates, key)
        for key in ("group_doc_key", "group_source_key", "group_parent_key", "group_section_key")
    }
    features = []
    for row in candidates:
        metadata = row.get("metadata") or {}
        title = " ".join(
            str(row.get(key) or metadata.get(key) or "")
            for key in ("title", "section_heading", "section_title_path", "source_path")
        )
        title_tokens = _tokens(title)
        text_tokens = _tokens(str(row.get("text") or "")[:1600])
        rerank_rank = max(1, int(row.get("rerank_rank") or 200))
        candidate_rank = max(1, int(row.get("candidate_rank") or 200))
        source_rank = max(1, int(row.get("source_rank") or candidate_rank))
        source_id = row.get("candidate_source_chunk_id")
        source = candidates_by_id.get(str(source_id), row)
        distance = abs(_position(row.get("chunk_id")) - _position(source_id)) / 150 if source_id else 99.0
        values = [
            float(row.get("rerank_z") or 0.0),
            float(row.get("pre_z") or 0.0),
            float(row.get("metadata_z") or 0.0),
            float(row.get("rerank_score") or 0.0),
            1.0 / math.log2(rerank_rank + 1),
            1.0 / math.log2(candidate_rank + 1),
            1.0 / math.log2(source_rank + 1),
            float(row.get("metadata_score") or 0.0),
            1.0 if row.get("candidate_source") == "retrieved" else 0.0,
            min(distance, 20.0) / 20.0,
            float(source.get("rerank_z") or 0.0),
            float(source.get("rerank_score") or 0.0),
            float(source.get("pre_z") or 0.0),
            1.0 if float(row.get("rerank_score") or -1000.0) <= -999.0 else 0.0,
            float(row.get("variant_z") or 0.0),
            float(row.get("variant_score") or 0.0),
            1.0 / math.log2(max(1, int(row.get("variant_best_rank") or 9999)) + 1),
            float(row.get("variant_match_count") or 0.0),
            float(source.get("variant_z") or 0.0),
            float(source.get("variant_score") or 0.0),
        ]
        for key in ("group_doc_key", "group_source_key", "group_parent_key", "group_section_key"):
            values.extend(groups[key].get(row.get(key), (0.0, 0.0, 0, 0.0)))
        values.extend([
            len(query_tokens & title_tokens) / max(1, len(query_tokens)),
            len(query_tokens & text_tokens) / max(1, len(query_tokens)),
            len(query_tokens & title_tokens),
            len(query_tokens & text_tokens),
            len(title_tokens),
            len(text_tokens),
        ])
        features.append(values)
    return np.asarray(features, dtype=float)


def _metrics(items: List[Dict[str, Any]], split: Dict[str, str], partition: str, model) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    metric_rows = []
    diagnostics = []
    for item in items:
        if split[item["qid"]] != partition:
            continue
        predictions = model.predict(item["features"])
        ordered = [
            dict(candidate)
            for _, candidate in sorted(zip(predictions, item["candidates"]), key=lambda pair: pair[0], reverse=True)
        ]
        ranked = ordered[:10]
        row = evaluate_retrieval(
            results=ranked,
            relevant=item["relevant_chunks"],
            graded_relevant=item["graded_relevant"],
            recall_ks=[1, 3, 5, 10], ndcg_ks=[3, 5, 10], hit_rate_ks=[1, 3, 5, 10],
        )
        metric_rows.append(row)
        diagnostics.append(_diagnostic_row(item, ordered, row))
    return mean_metrics(metric_rows), diagnostics


def _diagnostic_row(
    item: Dict[str, Any],
    ordered: List[Dict[str, Any]],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    relevant = item["relevant_chunks"]
    relevant_count = len(relevant)
    relevant_ranks = [
        index for index, candidate in enumerate(ordered, start=1)
        if candidate.get("chunk_id") in relevant
    ]
    candidate_relevant_count = len(relevant_ranks)
    ideal_recall_at_10 = min(10, relevant_count) / max(1, relevant_count)
    candidate_recall_ceiling_at_10 = min(10, candidate_relevant_count) / max(1, relevant_count)
    candidate_oracle = sorted(
        (candidate for candidate in ordered if candidate.get("chunk_id") in relevant),
        key=lambda candidate: float(item["graded_relevant"].get(candidate.get("chunk_id"), 0.0)),
        reverse=True,
    )[:10]
    oracle_metrics = evaluate_retrieval(
        results=candidate_oracle,
        relevant=relevant,
        graded_relevant=item["graded_relevant"],
        recall_ks=[10],
        ndcg_ks=[10],
        hit_rate_ks=[10],
    )
    return {
        "qid": item["qid"],
        "query": item["query"],
        "hit@10": metrics.get("hit_rate@10", 0.0),
        "recall@10": metrics.get("recall@10", 0.0),
        "ndcg@10": metrics.get("ndcg@10", 0.0),
        "relevant_count": relevant_count,
        "candidate_relevant_count": candidate_relevant_count,
        "candidate_recall": candidate_relevant_count / max(1, relevant_count),
        "ideal_recall@10": ideal_recall_at_10,
        "candidate_recall_ceiling@10": candidate_recall_ceiling_at_10,
        "candidate_oracle_ndcg@10": oracle_metrics.get("ndcg@10", 0.0),
        "relevant_ranks": relevant_ranks,
        "top10": [candidate.get("chunk_id") for candidate in ordered[:10]],
    }


def classify_diagnostics(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "miss": [row for row in rows if not row["relevant_ranks"]],
        "candidate_coverage_gap": [
            row for row in rows
            if int(row.get("candidate_relevant_count", len(row["relevant_ranks"]))) < int(row["relevant_count"])
        ],
        "top10_capacity_limited": [row for row in rows if int(row["relevant_count"]) > 10],
        "low_ndcg": [row for row in rows if float(row["ndcg@10"]) < 0.8],
        "multi_evidence_missing": [
            row for row in rows
            if int(row["relevant_count"]) > 1
            and float(row["recall@10"]) + 1e-12
            < float(row.get("candidate_recall_ceiling@10", min(10, len(row["relevant_ranks"])) / max(1, int(row["relevant_count"]))))
        ],
        "ranking_error": [row for row in rows if row["relevant_ranks"] and int(row["relevant_ranks"][0]) > 1],
    }


def summarize_candidate_ceiling(rows: List[Dict[str, Any]]) -> Dict[str, float | int]:
    """Aggregate candidate coverage separately from top-10 ranking efficiency."""
    if not rows:
        return {
            "query_count": 0,
            "candidate_recall": 0.0,
            "candidate_recall_ceiling@10": 0.0,
            "candidate_oracle_ndcg@10": 0.0,
            "observed_ndcg@10": 0.0,
            "ranking_efficiency": 0.0,
        }
    query_count = len(rows)
    candidate_recall = sum(float(row.get("candidate_recall", 0.0)) for row in rows) / query_count
    recall_ceiling = sum(float(row.get("candidate_recall_ceiling@10", 0.0)) for row in rows) / query_count
    oracle_ndcg = sum(float(row.get("candidate_oracle_ndcg@10", 0.0)) for row in rows) / query_count
    observed_ndcg = sum(float(row.get("ndcg@10", 0.0)) for row in rows) / query_count
    return {
        "query_count": query_count,
        "candidate_recall": candidate_recall,
        "candidate_recall_ceiling@10": recall_ceiling,
        "candidate_oracle_ndcg@10": oracle_ndcg,
        "observed_ndcg@10": observed_ndcg,
        "ranking_efficiency": observed_ndcg / oracle_ndcg if oracle_ndcg else 0.0,
    }


def _model_candidates():
    for leaf in (2, 4, 8, 12, 20):
        yield f"extra_trees_leaf_{leaf}", ExtraTreesRegressor(
            n_estimators=250, max_features=0.8, min_samples_leaf=leaf, n_jobs=-1, random_state=42,
        )
    for leaf in (4, 8, 12, 20):
        yield f"random_forest_leaf_{leaf}", RandomForestRegressor(
            n_estimators=250, max_features=0.8, min_samples_leaf=leaf, n_jobs=-1, random_state=42,
        )
    for leaf in (10, 20, 30, 50):
        yield f"hist_gradient_leaf_{leaf}", HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.07, max_leaf_nodes=15,
            min_samples_leaf=leaf, l2_regularization=1.0, random_state=42,
        )


def query_balanced_training_data(
    items: List[Dict[str, Any]],
    split: Dict[str, str],
    *,
    positive_group_weight: float,
    binary_targets: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    weight_rows: list[np.ndarray] = []
    for item in items:
        if split[item["qid"]] != "train":
            continue
        targets = np.asarray(item["targets"], dtype=float)
        positives = targets > 0
        positive_count = max(1, int(positives.sum()))
        negative_count = max(1, int((~positives).sum()))
        weights = np.where(
            positives,
            float(positive_group_weight) / positive_count,
            1.0 / negative_count,
        )
        feature_rows.append(np.asarray(item["features"], dtype=float))
        target_rows.append(positives.astype(float) if binary_targets else targets)
        weight_rows.append(weights)
    return np.vstack(feature_rows), np.hstack(target_rows), np.hstack(weight_rows)


def _balanced_model_candidates():
    for leaf in (4, 8, 12, 20):
        yield f"extra_trees_leaf_{leaf}", ExtraTreesRegressor(
            n_estimators=250, max_features=0.8, min_samples_leaf=leaf,
            n_jobs=-1, random_state=42,
        )
    for leaf in (8, 12):
        yield f"random_forest_leaf_{leaf}", RandomForestRegressor(
            n_estimators=250, max_features=0.8, min_samples_leaf=leaf,
            n_jobs=-1, random_state=42,
        )




def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/experiments/v2-20-learned-ranking/evaluation.json")
    parser.add_argument("--target-ndcg", type=float, default=0.8)
    parser.add_argument("--candidate-neighbor-window", type=int, default=2)
    parser.add_argument("--candidate-max-n", type=int, default=200)
    parser.add_argument("--reranker-batch-size", type=int, default=8)
    parser.add_argument(
        "--rerank-query-mode",
        choices=["original", "original_plus_variants"],
        default="original",
    )
    parser.add_argument(
        "--enable-query-variants",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--query-variant-weight", type=float, default=0.6)
    parser.add_argument("--fill-cache-misses", action="store_true")
    parser.add_argument(
        "--allow-missing-rerank-scores",
        action="store_true",
        help="Diagnostic only; formal validation requires complete reranker score coverage.",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Select and score on train/validation only; never read the held-out final partition.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Permit Hugging Face network access. The reproducible benchmark is offline by default.",
    )
    parser.add_argument(
        "--validation-candidates-output",
        default="results/experiments/v2-20-learned-ranking/validation_candidates.jsonl",
        help="Audit artifact written only in validation-only mode; never contains final rows.",
    )
    parser.add_argument("--llm-rerank-validation", action="store_true")
    parser.add_argument("--llm-query-limit", type=int, default=0, help="Smoke limit; 0 evaluates all validation queries.")
    parser.add_argument("--chat-model", default="")
    parser.add_argument(
        "--llm-rerank-cache",
        default="results/experiments/v2-20-learned-ranking/listwise_cache.jsonl",
    )
    args = parser.parse_args()

    if not args.allow_model_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    policy = get_policy(BENCHMARK_VERSION)
    queries = load_golden_queries(resolve_project_path(ROOT, policy.default_queries))
    split = deterministic_split(queries)
    scan_queries = None
    if args.validation_only:
        scan_queries_path = resolve_project_path(
            ROOT, "results/experiments/v2-20-learned-ranking/train_validation_queries.jsonl"
        )
        scan_queries_path.parent.mkdir(parents=True, exist_ok=True)
        with scan_queries_path.open("w", encoding="utf-8") as handle:
            for query in queries:
                if split[str(query["qid"])] != "final":
                    handle.write(json.dumps(query, ensure_ascii=False) + "\n")
        scan_queries = str(scan_queries_path)
    scan = _load_scan_module()
    scan_args = argparse.Namespace(
        benchmark_version=BENCHMARK_VERSION, queries=scan_queries,
        weighted_results_dir="results/experiments/v2-3-candidate-acquisition",
        rerank_score_cache="data/rerank_cache/v2/bge_reranker_v2_m3.jsonl",
        candidate_neighbor_window=args.candidate_neighbor_window,
        candidate_max_n=args.candidate_max_n, rerank_top_n=50,
        rerank_input_mode="metadata_context", rerank_input_neighbor_window=1,
        reranker_batch_size=args.reranker_batch_size,
        rerank_query_mode=args.rerank_query_mode,
        result_top_k=10, enable_metadata_boost=True, metadata_weight=0.75,
        fill_cache_misses=bool(args.fill_cache_misses), enrich_parent_context=True,
        require_complete_rerank_scores=not bool(args.allow_missing_rerank_scores),
        enable_query_variants=args.enable_query_variants,
        enable_query_routes=False, max_query_variants=6,
        query_variant_weight=args.query_variant_weight,
    )
    items, runtime = scan._build_candidates(scan_args, ROOT, load_config())
    for item in items:
        item["features"] = candidate_features(item["query"], item["candidates"])
        item["targets"] = np.asarray([
            float(item["graded_relevant"].get(candidate.get("chunk_id"), 0.0))
            for candidate in item["candidates"]
        ])

    train_x = np.vstack([item["features"] for item in items if split[item["qid"]] == "train"])
    train_y = np.hstack([item["targets"] for item in items if split[item["qid"]] == "train"])
    weights = np.where(train_y > 0, 8.0, 1.0)
    validation_results = []
    trained = []
    for name, model in _model_candidates():
        model.fit(train_x, train_y, sample_weight=weights)
        metrics, _ = _metrics(items, split, "validation", model)
        validation_results.append({"model": name, "metrics": metrics})
        trained.append((name, model, metrics))
    for binary_targets in (False, True):
        target_mode = "binary" if binary_targets else "graded"
        for positive_group_weight in (2.0, 4.0, 8.0):
            balanced_x, balanced_y, balanced_weights = query_balanced_training_data(
                items,
                split,
                positive_group_weight=positive_group_weight,
                binary_targets=binary_targets,
            )
            for model_name, model in _balanced_model_candidates():
                name = f"balanced_{target_mode}_pw{positive_group_weight:g}_{model_name}"
                model.fit(balanced_x, balanced_y, sample_weight=balanced_weights)
                metrics, _ = _metrics(items, split, "validation", model)
                validation_results.append({"model": name, "metrics": metrics})
                trained.append((name, model, metrics))
    name, model, validation_metrics = max(trained, key=lambda row: float(row[2].get("ndcg@10") or 0.0))
    validation_metrics, validation_rows = _metrics(items, split, "validation", model)
    validation_diagnostics = classify_diagnostics(validation_rows)
    validation_candidate_ceiling = summarize_candidate_ceiling(validation_rows)

    validation_rule_candidates = []
    llm_validation_metrics = None
    llm_validation_diagnostics = None
    llm_validation_query_count = 0
    if args.validation_only:
        # Compare learned ranking against the existing label-free fusion family on
        # validation only. This identifies whether the remaining error is model
        # generalization or a deficient candidate/ranking policy without peeking at final.
        validation_items = [item for item in items if split[item["qid"]] == "validation"]
        validation_rule_candidates = scan._scan(validation_items)[:20]
        audit_path = resolve_project_path(ROOT, args.validation_candidates_output)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("w", encoding="utf-8") as handle:
            for item in validation_items:
                handle.write(json.dumps({
                    "qid": item["qid"],
                    "query": item["query"],
                    "graded_relevant": item["graded_relevant"],
                    "candidates": item["candidates"],
                }, ensure_ascii=False) + "\n")
        if args.llm_rerank_validation:
            from retrieval.llm_listwise import CachedListwiseReranker
            from scripts.support.chat_model import (
                build_openai_client,
                choose_chat_model_name,
                resolve_chat_model_config,
            )

            chat_name = choose_chat_model_name(load_config(), args.chat_model)
            chat_cfg = resolve_chat_model_config(load_config().chat_models, chat_name)
            listwise = CachedListwiseReranker(
                build_openai_client(chat_cfg),
                chat_cfg.model,
                resolve_project_path(ROOT, args.llm_rerank_cache),
            )
            selected_validation_items = validation_items[: max(0, args.llm_query_limit) or None]
            metric_rows = []
            diagnostic_rows = []
            for item in selected_validation_items:
                ordered = listwise.rerank(item["query"], item["candidates"])
                ranked = ordered[:10]
                row = evaluate_retrieval(
                    results=ranked,
                    relevant=item["relevant_chunks"],
                    graded_relevant=item["graded_relevant"],
                    recall_ks=[1, 3, 5, 10], ndcg_ks=[3, 5, 10], hit_rate_ks=[1, 3, 5, 10],
                )
                metric_rows.append(row)
                diagnostic_rows.append(_diagnostic_row(item, ordered, row))
            llm_validation_metrics = mean_metrics(metric_rows)
            llm_validation_diagnostics = classify_diagnostics(diagnostic_rows)
            llm_validation_query_count = len(selected_validation_items)

    final_metrics: Dict[str, Any] | None = None
    final_candidate_ceiling: Dict[str, Any] | None = None
    diagnostics: Dict[str, List[Dict[str, Any]]] | None = validation_diagnostics if args.validation_only else None
    if not args.validation_only:
        # This branch is reserved for the one final acceptance run.
        final_metrics, final_rows = _metrics(items, split, "final", model)
        diagnostics = classify_diagnostics(final_rows)
        final_candidate_ceiling = summarize_candidate_ceiling(final_rows)
    acceptance_metrics = validation_metrics if args.validation_only else (final_metrics or {})
    payload = {
        "schema_version": 1,
        "split_policy": "stratified deterministic 60/20/20 by query_type and query_origin",
        "split_counts": dict(Counter(split.values())),
        "feature_names": FEATURE_NAMES,
        "selected_model": name,
        "validation_metrics": validation_metrics,
        "validation_diagnostic_counts": {
            key: len(value) for key, value in validation_diagnostics.items()
        },
        "validation_diagnostics": validation_diagnostics,
        "validation_candidate_ceiling": validation_candidate_ceiling,
        "validation_candidates": validation_results,
        "validation_rule_candidates": validation_rule_candidates,
        "llm_validation_metrics": llm_validation_metrics,
        "llm_validation_query_count": llm_validation_query_count,
        "llm_validation_diagnostic_counts": (
            {key: len(value) for key, value in llm_validation_diagnostics.items()}
            if llm_validation_diagnostics is not None else None
        ),
        "evaluation_mode": "validation_only" if args.validation_only else "final_acceptance",
        "final_metrics": final_metrics,
        "final_candidate_ceiling": final_candidate_ceiling,
        "target_ndcg@10": args.target_ndcg,
        "target_passed": float(acceptance_metrics.get("ndcg@10") or 0.0) >= args.target_ndcg,
        "diagnostic_counts": (
            {key: len(value) for key, value in diagnostics.items()} if diagnostics is not None else None
        ),
        "diagnostics": diagnostics,
        "runtime": runtime,
    }
    output = resolve_project_path(ROOT, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "selected_model": name,
        "split_counts": payload["split_counts"],
        "validation_ndcg@10": validation_metrics.get("ndcg@10"),
        "evaluation_mode": payload["evaluation_mode"],
        "final_ndcg@10": final_metrics.get("ndcg@10") if final_metrics is not None else None,
        "target_passed": payload["target_passed"],
        "diagnostic_counts": payload["diagnostic_counts"],
        "output": str(output),
    }, ensure_ascii=False))
    return 0 if payload["target_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
