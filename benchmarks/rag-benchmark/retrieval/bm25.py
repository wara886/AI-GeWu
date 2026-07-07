"""BM25 keyword retrieval using mixed Chinese/English tokenization."""

import os
import pickle
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi

from .bm25_tokenizer import mixed_tokenize


class BM25Retriever:
    """BM25 keyword retriever for mixed Chinese questions and technical docs."""

    def __init__(
        self,
        chunks: List[Dict],
        chunk_id_to_idx: Dict[str, int],
        bm25_index: Optional[BM25Okapi] = None,
    ):
        self._chunks = chunks
        self._chunk_id_to_idx = chunk_id_to_idx

        if bm25_index is not None:
            self._bm25 = bm25_index
        else:
            print("Tokenizing corpus with mixed tokenizer for BM25...")
            tokenized_corpus = [
                mixed_tokenize(c["text"])
                for c in chunks
            ]
            self._bm25 = BM25Okapi(tokenized_corpus)

    @property
    def name(self) -> str:
        return "BM25(mixed)"

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Search using BM25 keyword matching.

        Args:
            query: Search query (tokenized with jieba internally).
            top_k: Number of results to return.

        Returns:
            List of {chunk_id, doc_id, text, source, score, rank}
            sorted by BM25 score descending.
        """
        tokenized_query = mixed_tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] <= 0:
                continue
            chunk = self._chunks[idx]
            row = {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "text": chunk["text"],
                "source": chunk.get("source", ""),
                "score": float(scores[idx]),
                "rank": rank + 1,
            }
            _copy_optional_metadata(chunk, row)
            results.append(row)

        return results

    def save(self, path: str):
        """Save BM25 index to disk."""
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "bm25": self._bm25,
                "chunks": self._chunks,
                "chunk_id_to_idx": self._chunk_id_to_idx,
            }, f)

    @staticmethod
    def load(path: str, chunks: List[Dict], chunk_id_to_idx: Dict[str, int]) -> "BM25Retriever":
        """Load BM25 index from disk, rebuilding legacy corpus-only files."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        stored_chunks = data.get("chunks") or chunks
        stored_mapping = data.get("chunk_id_to_idx") or chunk_id_to_idx
        bm25_index = data.get("bm25")
        stored_ids = [chunk.get("chunk_id") for chunk in stored_chunks]
        current_ids = [chunk.get("chunk_id") for chunk in chunks]
        if bm25_index is None or stored_ids != current_ids:
            retriever = BM25Retriever(chunks, chunk_id_to_idx)
            retriever.save(path)
            return retriever
        return BM25Retriever(
            chunks=chunks,
            chunk_id_to_idx=chunk_id_to_idx,
            bm25_index=bm25_index,
        )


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
