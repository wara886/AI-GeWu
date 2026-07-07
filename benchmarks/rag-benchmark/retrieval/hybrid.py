"""
Hybrid retrieval — Reciprocal Rank Fusion (RRF) over dense + BM25 results.

Matches AGI-saber's RRF strategy with configurable k constant.
"""

from typing import List, Dict, Optional


class HybridRetriever:
    """
    Hybrid dense + BM25 retrieval with RRF fusion.

    RRF formula: score(d) = Σ 1/(k + rank_i(d))
    where rank_i(d) is the one-based rank of document d in system i.
    """

    def __init__(
        self,
        dense_retriever,
        bm25_retriever,
        rrf_constant_k: int = 60,
        top_k_fetch_multiplier: int = 2,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        """
        Args:
            dense_retriever: DenseRetriever instance.
            bm25_retriever: BM25Retriever instance.
            rrf_constant_k: RRF k constant (default 60, matching AGI-saber).
            top_k_fetch_multiplier: Fetch top_k * multiplier candidates from each
                                   system before fusion (default 2).
        """
        self._dense = dense_retriever
        self._bm25 = bm25_retriever
        self._k = rrf_constant_k
        self._mult = top_k_fetch_multiplier
        self._dense_weight = float(dense_weight)
        self._bm25_weight = float(bm25_weight)

    @property
    def name(self) -> str:
        return (
            f"Hybrid({self._dense.embedder_name}+BM25,"
            f"RRF_k={self._k},fetch_x={self._mult},"
            f"dense_w={self._dense_weight:g},bm25_w={self._bm25_weight:g})"
        )

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Perform hybrid search: dense + BM25 → RRF fusion.

        Args:
            query: Search query.
            top_k: Number of final results to return.

        Returns:
            List of {chunk_id, doc_id, text, source, score, rank, dense_score, bm25_score}
            sorted by RRF score descending.
        """
        fetch_k = top_k * self._mult

        # Get results from both systems
        dense_results = self._dense.search(query, top_k=fetch_k)
        bm25_results = self._bm25.search(query, top_k=fetch_k)

        # RRF fusion
        rrf_scores: Dict[str, dict] = {}

        for rank, r in enumerate(dense_results, start=1):
            cid = r["chunk_id"]
            rrf_scores[cid] = {
                "chunk_id": cid,
                "doc_id": r["doc_id"],
                "text": r["text"],
                "source": r.get("source", ""),
                "rrf_score": self._dense_weight / (self._k + rank),
                "dense_score": r["score"],
                "bm25_score": 0.0,
            }
            _copy_optional_metadata(r, rrf_scores[cid])

        for rank, r in enumerate(bm25_results, start=1):
            cid = r["chunk_id"]
            if cid in rrf_scores:
                entry = rrf_scores[cid]
                entry["rrf_score"] += self._bm25_weight / (self._k + rank)
                entry["bm25_score"] = r["score"]
                _copy_optional_metadata(r, entry)
            else:
                rrf_scores[cid] = {
                    "chunk_id": cid,
                    "doc_id": r["doc_id"],
                    "text": r["text"],
                    "source": r.get("source", ""),
                    "rrf_score": self._bm25_weight / (self._k + rank),
                    "dense_score": 0.0,
                    "bm25_score": r["score"],
                }
                _copy_optional_metadata(r, rrf_scores[cid])

        # Sort by RRF score descending
        sorted_results = sorted(
            rrf_scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True,
        )

        # Assign final ranks
        for rank, r in enumerate(sorted_results[:top_k], start=1):
            r["rank"] = rank
            r["score"] = r["rrf_score"]
            r["scores"] = {
                "dense": r["dense_score"],
                "bm25": r["bm25_score"],
                "rrf": r["rrf_score"],
            }

        return sorted_results[:top_k]


def _copy_optional_metadata(source: Dict, target: Dict) -> None:
    for field_name in (
        "title",
        "source_path",
        "source_url",
        "language",
        "domain",
        "parent_content",
        "parent_chunk_idx",
        "section_title_path",
        "section_heading",
        "metadata",
    ):
        if field_name in source and source[field_name] and not target.get(field_name):
            target[field_name] = source[field_name]
