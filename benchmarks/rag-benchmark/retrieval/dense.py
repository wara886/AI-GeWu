"""
Dense retrieval via FAISS inner-product (cosine) search.
"""

from typing import Any, Dict, List

import numpy as np

from .embedders import Embedder


class DenseRetriever:
    """Dense (semantic) retriever using FAISS flat index."""

    def __init__(
        self,
        index: Any,
        embedder: Embedder,
        chunks: List[Dict],
        chunk_id_to_idx: Dict[str, int],
    ):
        self._index = index
        self._embedder = embedder
        self._chunks = chunks
        self._chunk_id_to_idx = chunk_id_to_idx

    @property
    def name(self) -> str:
        return f"Dense({self._embedder.name})"

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Search for top-K relevant chunks using dense vector similarity.

        Args:
            query: The search query.
            top_k: Number of results to return.

        Returns:
            List of {chunk_id, doc_id, text, source, score, rank}
            sorted by score descending.
        """
        # Embed query
        query_vec = self._embedder.embed_one(query)
        query_arr = np.array([query_vec], dtype=np.float32)
        query_norm = np.linalg.norm(query_arr)
        if query_norm > 0:
            query_arr = query_arr / query_norm

        # Search
        scores, indices = self._index.search(query_arr, min(top_k, self._index.ntotal))

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            row = {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "text": chunk["text"],
                "source": chunk.get("source", ""),
                "score": float(score),
                "rank": rank + 1,
            }
            _copy_optional_metadata(chunk, row)
            results.append(row)

        return results


def _copy_optional_metadata(chunk: Dict, row: Dict) -> None:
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
        if field_name in chunk:
            row[field_name] = chunk[field_name]
