"""
Text chunker — fixed-size sliding window with overlap.

Matches AGI-saber's chunking strategy for benchmark consistency.
"""

from typing import Any, Dict, List, Mapping


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = 200,
    chunk_overlap: int = 50,
    source: str = "",
    document: Mapping[str, Any] = None,
) -> List[Dict]:
    """
    Split text into overlapping chunks using a fixed-size sliding window.

    Operates on Unicode characters (runes), not bytes — matching AGI-saber's
    approach. Step size = chunk_size - chunk_overlap (e.g., 200 - 50 = 150).

    Args:
        text: Full document text.
        doc_id: Document identifier.
        chunk_size: Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.
        source: Source name (e.g., "juejin").

    Returns:
        List of dicts: [{chunk_id, doc_id, text, source}, ...]
    """
    step = chunk_size - chunk_overlap
    if step <= 0:
        raise ValueError("chunk_size must be > chunk_overlap")

    document = dict(document or {})
    chunks = []
    for i in range(0, max(len(text), 1), step):
        # If step would overshoot an already-covered end, stop
        if i > 0 and i + chunk_overlap >= len(text):
            break

        chunk_text = text[i:i + chunk_size]
        if not chunk_text.strip():
            continue

        chunk_end = min(i + chunk_size, len(text))
        metadata = dict(document.get("metadata") or {})
        metadata.update({
            "chunk_start": i,
            "chunk_end": chunk_end,
        })
        chunks.append({
            "chunk_id": f"{doc_id}_{i:06d}",
            "doc_id": doc_id,
            "text": chunk_text,
            "source": source,
            "title": document.get("title", ""),
            "source_url": document.get("source_url", ""),
            "repo_url": document.get("repo_url", ""),
            "source_path": document.get("source_path", ""),
            "commit_sha": document.get("commit_sha", ""),
            "license_spdx": document.get("license_spdx", ""),
            "language": document.get("language", ""),
            "domain": document.get("domain", ""),
            "content_sha256": document.get("content_sha256", ""),
            "corpus_type": document.get("corpus_type", ""),
            "metadata": metadata,
        })

    return chunks


def chunk_all_documents(
    documents: List[Dict],
    chunk_size: int = 200,
    chunk_overlap: int = 50,
) -> List[Dict]:
    """
    Chunk a list of documents.

    Args:
        documents: Canonical document records.
        chunk_size, chunk_overlap: Chunking parameters.

    Returns:
        List of all chunks across all documents.
    """
    all_chunks = []
    for doc in documents:
        chunks = chunk_text(
            text=doc["text"],
            doc_id=doc["doc_id"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source=doc.get("source", ""),
            document=doc,
        )
        all_chunks.extend(chunks)
    return all_chunks
