"""
Retrieval evaluation metrics: Recall@K, MRR, NDCG@K, HitRate@K.

All metrics operate on standard data formats:
- relevant: set of chunk_ids that are relevant to the query
- graded_relevant: dict of {chunk_id: relevance_score} for NDCG
- results: list of {chunk_id, score, rank} from a retriever
"""

from numbers import Real
from typing import Set, Dict, List
import math
import numpy as np


def recall_at_k(relevant: Set[str], results: List[Dict], k: int) -> float:
    """
    Recall@K = |relevant ∩ top_k| / |relevant|

    Measures what fraction of all relevant documents appear in top-K results.
    """
    if not relevant:
        return 0.0

    top_k_ids = {r["chunk_id"] for r in results[:k]}
    retrieved_relevant = len(relevant & top_k_ids)
    return retrieved_relevant / len(relevant)


def mrr(relevant: Set[str], results: List[Dict]) -> float:
    """
    Mean Reciprocal Rank.

    MRR = 1 / rank_of_first_relevant_item
    Returns 0 if no relevant document is found in results.
    """
    for rank, r in enumerate(results, start=1):
        if r["chunk_id"] in relevant:
            return 1.0 / rank
    return 0.0


def dcg(relevance_scores: List[float], k: int) -> float:
    """
    Discounted Cumulative Gain @ K.

    DCG@K = Σ (2^rel_i - 1) / log2(i + 1)  for i = 1..K

    Uses the "industry standard" formulation with log2 discount.
    """
    dcg_val = 0.0
    for i in range(min(k, len(relevance_scores))):
        rel = relevance_scores[i]
        dcg_val += (2 ** rel - 1) / math.log2(i + 2)  # i+2 because log2(1) = 0
    return dcg_val


def ndcg_at_k(
    graded_relevant: Dict[str, int],
    results: List[Dict],
    k: int,
) -> float:
    """
    NDCG@K = DCG@K / IDCG@K

    Where:
    - DCG@K uses the graded relevance of the retrieved results in top-K.
    - IDCG@K uses the ideal (best possible) DCG given the relevance scores
      available in the ground truth.

    graded_relevant: {chunk_id: relevance_score}
        relevance_score should be 0 (not relevant), 1 (partially), 2 (fully)
    """
    if not graded_relevant:
        return 0.0

    # Get relevance scores for top-K results (0 if not in ground truth)
    relevance_scores = []
    for r in results[:k]:
        rel = graded_relevant.get(r["chunk_id"], 0)
        relevance_scores.append(float(rel))

    # Compute DCG@K
    dcg_k = dcg(relevance_scores, k)

    # Compute IDCG@K: ideal ranking sorted by ground-truth relevance
    ideal_relevance = sorted(
        [float(v) for v in graded_relevant.values()],
        reverse=True,
    )
    # Only take top-K scores (could be fewer than K items in ground truth)
    ideal_k = min(k, len(ideal_relevance))
    idcg_k = dcg(ideal_relevance, ideal_k)

    if idcg_k == 0:
        return 0.0

    return dcg_k / idcg_k


def hit_rate_at_k(relevant: Set[str], results: List[Dict], k: int) -> float:
    """
    HitRate@K = 1 if any relevant document in top-K else 0.

    Simple binary metric: "was anything relevant found?"
    """
    top_k_ids = {r["chunk_id"] for r in results[:k]}
    return 1.0 if relevant & top_k_ids else 0.0


def doc_recall_at_k(relevant_doc_ids: Set[str], results: List[Dict], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    top_k_doc_ids = {r.get("doc_id") for r in results[:k]}
    return len(relevant_doc_ids & top_k_doc_ids) / len(relevant_doc_ids)


def doc_hit_rate_at_k(relevant_doc_ids: Set[str], results: List[Dict], k: int) -> float:
    top_k_doc_ids = {r.get("doc_id") for r in results[:k]}
    return 1.0 if relevant_doc_ids & top_k_doc_ids else 0.0


def evaluate_retrieval(
    results: List[Dict],
    relevant: Set[str],
    graded_relevant: Dict[str, int],
    recall_ks: List[int] = None,
    ndcg_ks: List[int] = None,
    hit_rate_ks: List[int] = None,
) -> Dict:
    """
    Comprehensive evaluation of a single retrieval result.

    Args:
        results: Ranked list of {chunk_id, score, rank, ...}
        relevant: Set of relevant chunk_ids (binary).
        graded_relevant: Dict of {chunk_id: relevance_score} (graded).
        recall_ks: List of K values for Recall@K.
        ndcg_ks: List of K values for NDCG@K.
        hit_rate_ks: List of K values for HitRate@K.

    Returns:
        Dict of metric_name → value.
    """
    if recall_ks is None:
        recall_ks = [1, 3, 5, 10]
    if ndcg_ks is None:
        ndcg_ks = [3, 5, 10]
    if hit_rate_ks is None:
        hit_rate_ks = [1, 3, 5, 10]

    metrics = {}

    # MRR
    metrics["mrr"] = mrr(relevant, results)

    # Recall@K
    for k in recall_ks:
        metrics[f"recall@{k}"] = recall_at_k(relevant, results, k)

    # NDCG@K
    for k in ndcg_ks:
        metrics[f"ndcg@{k}"] = ndcg_at_k(graded_relevant, results, k)

    # HitRate@K
    for k in hit_rate_ks:
        metrics[f"hit_rate@{k}"] = hit_rate_at_k(relevant, results, k)

    return metrics


def evaluate_doc_level_retrieval(
    results: List[Dict],
    relevant_doc_ids: Set[str],
    recall_ks: List[int] = None,
    hit_rate_ks: List[int] = None,
) -> Dict:
    if recall_ks is None:
        recall_ks = [1, 3, 5, 10]
    if hit_rate_ks is None:
        hit_rate_ks = [1, 3, 5, 10]

    metrics = {}
    for k in recall_ks:
        metrics[f"doc_recall@{k}"] = doc_recall_at_k(relevant_doc_ids, results, k)
    for k in hit_rate_ks:
        metrics[f"doc_hit_rate@{k}"] = doc_hit_rate_at_k(relevant_doc_ids, results, k)
    return metrics


def mean_metrics(metrics_list: List[Dict]) -> Dict:
    """Average metrics across multiple queries."""
    if not metrics_list:
        return {}

    # Collect all metric names
    all_keys = set()
    for m in metrics_list:
        all_keys.update(m.keys())

    averaged = {}
    for key in sorted(all_keys):
        values = [
            m[key]
            for m in metrics_list
            if key in m and isinstance(m[key], Real) and not isinstance(m[key], bool)
        ]
        if values:
            averaged[key] = float(np.mean(values))

    return averaged
