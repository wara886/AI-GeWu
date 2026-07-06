"""Candidate expansion wrappers used by retrieval experiments."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence


AUXILIARY_SCORE_FIELDS = (
    "scores",
    "metadata_score",
    "fusion_sources",
    "base_score",
    "rrf_score",
    "dense_score",
    "bm25_score",
)


def _chunk_sort_key(chunk: Dict) -> tuple[int, str]:
    metadata = chunk.get("metadata") or {}
    return (
        int(metadata.get("chunk_start", metadata.get("chunk_index", 0)) or 0),
        str(chunk.get("chunk_id") or ""),
    )


class CandidateWindowRetriever:
    """Expand top-k candidates with same-document neighboring chunks."""

    def __init__(
        self,
        base_retriever,
        chunks: Sequence[Dict],
        *,
        mode: str = "topk",
        neighbor_window: int = 1,
        candidate_max_n: int = 100,
    ):
        if mode not in {"topk", "doc_window"}:
            raise ValueError(f"unsupported candidate context mode: {mode}")
        self._base = base_retriever
        self._chunks_by_id = {str(chunk.get("chunk_id")): chunk for chunk in chunks}
        self._mode = mode
        self._neighbor_window = max(0, int(neighbor_window))
        self._candidate_max_n = max(1, int(candidate_max_n))
        self._chunks_by_doc: Dict[str, List[Dict]] = defaultdict(list)
        for chunk in chunks:
            doc_id = str(chunk.get("doc_id") or "")
            if doc_id:
                self._chunks_by_doc[doc_id].append(chunk)
        for doc_chunks in self._chunks_by_doc.values():
            doc_chunks.sort(key=_chunk_sort_key)

    @property
    def name(self) -> str:
        if self._mode == "topk":
            return getattr(self._base, "name", "base")
        return (
            f"DocWindow({getattr(self._base, 'name', 'base')},"
            f"w{self._neighbor_window},max{self._candidate_max_n})"
        )

    @property
    def embedder_name(self) -> str:
        return getattr(self._base, "embedder_name", self.name)

    def _neighbors_for(self, result: Dict) -> List[Dict]:
        chunk_id = str(result.get("chunk_id") or "")
        chunk = self._chunks_by_id.get(chunk_id)
        if not chunk:
            return []
        doc_id = str(chunk.get("doc_id") or "")
        doc_chunks = self._chunks_by_doc.get(doc_id) or []
        try:
            center = next(index for index, item in enumerate(doc_chunks) if item.get("chunk_id") == chunk_id)
        except StopIteration:
            return []
        start = max(0, center - self._neighbor_window)
        end = min(len(doc_chunks), center + self._neighbor_window + 1)
        return doc_chunks[start:end]

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        if self._mode == "topk":
            return self._base.search(query, top_k=top_k)

        base_results = self._base.search(query, top_k=top_k)
        cap = max(top_k, self._candidate_max_n)
        expanded: List[Dict] = []
        seen: set[str] = set()

        def append_candidate(candidate: Dict, *, source: Dict, source_rank: int, source_kind: str) -> None:
            if len(expanded) >= cap:
                return
            chunk_id = str(candidate.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen:
                return
            seen.add(chunk_id)
            chunk = self._chunks_by_id.get(chunk_id, candidate)
            row = dict(chunk)
            row.update({
                "chunk_id": chunk_id,
                "doc_id": candidate.get("doc_id") or chunk.get("doc_id"),
                "text": candidate.get("text") or chunk.get("text") or "",
                "score": float(source.get("score", 0.0)),
                "rank": len(expanded) + 1,
                "candidate_source": source_kind,
                "candidate_source_chunk_id": source.get("chunk_id"),
                "candidate_source_rank": source_rank,
            })
            for field_name in AUXILIARY_SCORE_FIELDS:
                value = candidate.get(field_name)
                if value is None and source_kind == "doc_window":
                    value = source.get(field_name)
                if value is not None:
                    row[field_name] = value
            expanded.append(row)

        for source_rank, result in enumerate(base_results, start=1):
            append_candidate(
                result,
                source=result,
                source_rank=source_rank,
                source_kind="retrieved",
            )
            for neighbor in self._neighbors_for(result):
                append_candidate(
                    neighbor,
                    source=result,
                    source_rank=source_rank,
                    source_kind="doc_window",
                )
            if len(expanded) >= cap:
                break

        return expanded[:cap]
