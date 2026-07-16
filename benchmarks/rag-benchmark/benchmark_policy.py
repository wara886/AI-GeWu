"""Versioned benchmark policies for Golden Query datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


QueryPlan = Dict[str, Dict[str, int]]


@dataclass(frozen=True)
class BenchmarkPolicy:
    version: str
    prompt_version: str
    query_plan: QueryPlan
    qid_prefix: str
    query_count: int
    min_reviewed: int
    min_avg_relevant_chunks: float
    default_queries: str
    default_review_csv: str
    default_results_dir: str
    default_bm25_candidates: int
    default_dense_candidates: int
    default_hard_negatives: int
    default_neighbor_window: int
    default_judge_document_candidates: bool


POLICIES: Dict[str, BenchmarkPolicy] = {
    "v1": BenchmarkPolicy(
        version="v1",
        prompt_version="golden-v1.0",
        query_plan={
            "factual": {"document": 10, "scenario": 10},
            "procedural": {"document": 8, "scenario": 7},
            "comparative": {"document": 5, "scenario": 5},
            "troubleshooting": {"document": 2, "scenario": 3},
        },
        qid_prefix="q_",
        query_count=50,
        min_reviewed=10,
        min_avg_relevant_chunks=1.0,
        default_queries="data/golden_queries/queries.jsonl",
        default_review_csv="data/golden_queries/review.csv",
        default_results_dir="results",
        default_bm25_candidates=12,
        default_dense_candidates=12,
        default_hard_negatives=4,
        default_neighbor_window=0,
        default_judge_document_candidates=False,
    ),
    "v2": BenchmarkPolicy(
        version="v2",
        prompt_version="golden-v2.0",
        query_plan={
            "factual": {"document": 20, "scenario": 20},
            "procedural": {"document": 22, "scenario": 23},
            "comparative": {"document": 15, "scenario": 15},
            "troubleshooting": {"document": 18, "scenario": 17},
        },
        qid_prefix="qv2_",
        query_count=150,
        min_reviewed=30,
        min_avg_relevant_chunks=2.0,
        default_queries="data/golden_queries/v2/queries.jsonl",
        default_review_csv="data/golden_queries/v2/review.csv",
        default_results_dir="results/v2",
        default_bm25_candidates=30,
        default_dense_candidates=30,
        default_hard_negatives=5,
        default_neighbor_window=2,
        default_judge_document_candidates=True,
    ),
    "v2.20": BenchmarkPolicy(
        version="v2.20",
        prompt_version="golden-v2.20",
        query_plan={
            "factual": {"document": 20, "scenario": 20},
            "procedural": {"document": 22, "scenario": 23},
            "comparative": {"document": 15, "scenario": 15},
            "troubleshooting": {"document": 18, "scenario": 17},
        },
        qid_prefix="qv2_",
        query_count=150,
        min_reviewed=150,
        min_avg_relevant_chunks=2.0,
        default_queries="data/golden_queries/v2_20/queries.jsonl",
        default_review_csv="data/golden_queries/v2_20/double_review.csv",
        default_results_dir="results/v2_20",
        default_bm25_candidates=30,
        default_dense_candidates=30,
        default_hard_negatives=5,
        default_neighbor_window=2,
        default_judge_document_candidates=True,
    ),
}


def get_policy(version: str) -> BenchmarkPolicy:
    try:
        return POLICIES[version]
    except KeyError as exc:
        allowed = ", ".join(sorted(POLICIES))
        raise ValueError(f"unknown benchmark version {version!r}; expected one of: {allowed}") from exc


def query_slots(policy: BenchmarkPolicy) -> List[dict]:
    slots = []
    for query_type, origins in policy.query_plan.items():
        for origin, count in origins.items():
            slots.extend({"query_type": query_type, "origin": origin} for _ in range(count))
    document = [slot for slot in slots if slot["origin"] == "document"]
    scenario = [slot for slot in slots if slot["origin"] == "scenario"]
    interleaved = []
    for index in range(max(len(document), len(scenario))):
        if index < len(document):
            interleaved.append(document[index])
        if index < len(scenario):
            interleaved.append(scenario[index])
    return interleaved


def resolve_project_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path
