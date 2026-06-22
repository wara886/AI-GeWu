"""
Index building — FAISS for dense retrieval, BM25 corpus for keyword retrieval.

Builds and saves indices independently so they can be reused across eval runs.
"""

from __future__ import annotations

import os
import pickle
from typing import TYPE_CHECKING, Dict, List

import numpy as np
from tqdm import tqdm

from .embedders import Embedder

if TYPE_CHECKING:
    import faiss


def build_faiss_index(
    chunks: List[Dict],
    embedder: Embedder,
    index_path: str,
    chunk_id_to_idx: Dict[str, int],
    batch_size: int = 32,
) -> faiss.Index:
    """
    Build a FAISS index (IndexFlatIP, cosine) for dense retrieval.

    Embeds all chunks, builds a flat (exact) inner-product index.
    Since vectors are normalized, inner product = cosine similarity.

    Args:
        chunks: List of {chunk_id, text, ...}
        embedder: Embedder instance.
        index_path: Where to save the .faiss file.
        chunk_id_to_idx: Mapping from chunk_id to its position in `chunks`
                         (will be populated here).
        batch_size: Embedding batch size.

    Returns:
        The built FAISS index.
    """
    print(f"Building FAISS index for {embedder.name}...")
    os.makedirs(os.path.dirname(index_path), exist_ok=True)

    # Build mapping
    for idx, c in enumerate(chunks):
        chunk_id_to_idx[c["chunk_id"]] = idx

    all_texts = [c["text"] for c in chunks]
    all_vectors = []

    for i in tqdm(range(0, len(all_texts), batch_size), desc=f"Embedding ({embedder.name})"):
        batch = all_texts[i:i + batch_size]
        vectors = embedder.embed(batch)
        all_vectors.extend(vectors)

    # Convert to float32 numpy array
    emb_matrix = np.array(all_vectors, dtype=np.float32)

    # Normalize for cosine (inner product)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    emb_matrix = emb_matrix / norms

    # Import FAISS only after PyTorch embedding finishes. On macOS arm64,
    # importing FAISS before PyTorch can make the first model forward segfault.
    import faiss

    # Build FAISS index
    dim = embedder.dimension
    index = faiss.IndexFlatIP(dim)
    index.add(emb_matrix)

    # Save
    faiss.write_index(index, index_path)
    print(f"  -> Saved to {index_path} ({index.ntotal} vectors, dim={dim})")
    return index


def build_bm25_corpus(
    chunks: List[Dict],
    corpus_path: str,
    chunk_id_to_idx: Dict[str, int],
) -> dict:
    """
    Build a BM25 corpus using mixed Chinese/English tokenization.

    BM25OKapi from rank_bm25 operates on tokenized texts.
    We save the tokenized corpus and the original chunk list.

    Args:
        chunks: List of {chunk_id, text, ...}
        corpus_path: Where to save the .pkl file.
        chunk_id_to_idx: Mapping from chunk_id to its position in `chunks`.

    Returns:
        {
            "bm25": fitted BM25Okapi instance,
            "chunks": list of chunk dicts,
            "chunk_id_to_idx": dict,
        }
    """
    from rank_bm25 import BM25Okapi
    from .bm25_tokenizer import mixed_tokenize

    print("Building BM25 corpus with mixed tokenization...")
    os.makedirs(os.path.dirname(corpus_path), exist_ok=True)

    for idx, c in enumerate(chunks):
        chunk_id_to_idx[c["chunk_id"]] = idx

    tokenized_corpus = [mixed_tokenize(chunk["text"]) for chunk in chunks]
    corpus = {
        "bm25": BM25Okapi(tokenized_corpus),
        "chunks": chunks,
        "chunk_id_to_idx": chunk_id_to_idx,
    }

    with open(corpus_path, "wb") as f:
        pickle.dump(corpus, f)
    print(f"  -> Saved to {corpus_path} ({len(chunks)} chunks)")

    return corpus


def load_faiss_index(index_path: str) -> faiss.Index:
    """Load a saved FAISS index."""
    import faiss

    return faiss.read_index(index_path)


def load_bm25_corpus(corpus_path: str) -> dict:
    """Load saved BM25 corpus."""
    with open(corpus_path, "rb") as f:
        return pickle.load(f)
