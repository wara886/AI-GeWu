"""
Query rewrite retrieval wrapper.

Runs the original query and cached rewrites through the same base retriever, then
fuses all candidate lists with RRF. This keeps query expansion isolated from the
underlying Dense/BM25/Hybrid implementation.
"""

from typing import Dict, Iterable, List


class QueryRewriteRetriever:
    """Fuse base retriever results from the original query and its rewrites."""

    def __init__(
        self,
        base_retriever,
        rewrites_by_query: Dict[str, List[str]],
        rrf_k: int = 60,
        fetch_multiplier: int = 2,
        original_weight: float = 1.0,
        rewrite_weight: float = 1.0,
    ):
        self._base = base_retriever
        self._rewrites_by_query = rewrites_by_query
        self._rrf_k = int(rrf_k)
        self._mult = int(fetch_multiplier)
        self._original_weight = float(original_weight)
        self._rewrite_weight = float(rewrite_weight)

    @property
    def name(self) -> str:
        base_name = getattr(self._base, "name", self._base.__class__.__name__)
        return (
            f"QueryRewrite({base_name},RRF_k={self._rrf_k},fetch_x={self._mult},"
            f"ow={self._original_weight:g},ew={self._rewrite_weight:g})"
        )

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        fetch_k = max(1, top_k * self._mult)
        variants = [query, *self._rewrites_by_query.get(query, [])]

        fused: Dict[str, Dict] = {}
        for variant_index, variant in enumerate(_dedupe_preserve_order(variants)):
            results = self._base.search(variant, top_k=fetch_k)
            source_key = "original" if variant_index == 0 else f"rewrite_{variant_index}"
            weight = self._original_weight if variant_index == 0 else self._rewrite_weight

            for rank, result in enumerate(results, start=1):
                cid = result["chunk_id"]
                contribution = weight / (self._rrf_k + rank)
                if cid not in fused:
                    fused[cid] = {
                        "chunk_id": cid,
                        "doc_id": result["doc_id"],
                        "text": result["text"],
                        "source": result.get("source", ""),
                        "rewrite_rrf_score": 0.0,
                        "variant_scores": {},
                        "variant_weights": {},
                        "matched_queries": [],
                    }
                    _copy_optional_metadata(result, fused[cid])
                fused[cid]["rewrite_rrf_score"] += contribution
                fused[cid]["variant_scores"][source_key] = result.get("score", 0.0)
                fused[cid]["variant_weights"][source_key] = weight
                fused[cid]["matched_queries"].append(variant)

        sorted_results = sorted(
            fused.values(),
            key=lambda item: item["rewrite_rrf_score"],
            reverse=True,
        )

        for rank, result in enumerate(sorted_results[:top_k], start=1):
            result["rank"] = rank
            result["score"] = result["rewrite_rrf_score"]
            result["scores"] = {
                "query_rewrite_rrf": result["rewrite_rrf_score"],
                **result["variant_scores"],
            }

        return sorted_results[:top_k]


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    deduped = []
    for item in items:
        normalized = item.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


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
        "candidate_source",
        "candidate_source_rank",
        "candidate_source_chunk_id",
        "metadata",
    ):
        if field_name in source and source[field_name] and not target.get(field_name):
            target[field_name] = source[field_name]
