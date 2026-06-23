"""Context assembly strategies for RAG generation experiments."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple


def _metadata_for(chunk: Dict) -> Dict:
    return {
        "chunk_id": chunk.get("chunk_id"),
        "doc_id": chunk.get("doc_id"),
        "source": chunk.get("source", ""),
        "title": chunk.get("title", ""),
        "source_url": chunk.get("source_url", ""),
    }


def _append_with_budget(
    contexts: List[str],
    metadata: List[Dict],
    chunk: Dict,
    seen: set,
    max_context_chars: int,
) -> bool:
    chunk_id = chunk.get("chunk_id")
    if not chunk_id or chunk_id in seen:
        return True
    text = str(chunk.get("text") or "")
    if not text:
        return True
    used = sum(len(item) for item in contexts)
    separator_budget = 2 * len(contexts)
    if contexts and used + separator_budget + len(text) > max_context_chars:
        return False
    if not contexts and len(text) > max_context_chars:
        text = text[:max_context_chars]
    contexts.append(text)
    metadata.append(_metadata_for(chunk))
    seen.add(chunk_id)
    return True


def _sort_key(chunk: Dict) -> Tuple[int, str]:
    metadata = chunk.get("metadata") or {}
    start = metadata.get("chunk_start", metadata.get("chunk_index", 0))
    try:
        start_value = int(start)
    except (TypeError, ValueError):
        start_value = 0
    return start_value, str(chunk.get("chunk_id") or "")


def build_contexts(
    results: Sequence[Dict],
    chunks: Sequence[Dict] | None = None,
    *,
    mode: str = "topk",
    neighbor_window: int = 1,
    max_context_chars: int = 12000,
) -> tuple[List[str], List[Dict]]:
    """Build generation contexts from retrieval results.

    ``topk`` keeps the retrieved chunks as-is. ``doc_window`` expands each hit
    with same-document neighboring chunks ordered by chunk_start/chunk_index.
    """
    contexts: List[str] = []
    metadata: List[Dict] = []
    seen: set = set()
    max_context_chars = int(max_context_chars)

    if mode == "topk" or not chunks:
        for result in results:
            if not _append_with_budget(contexts, metadata, result, seen, max_context_chars):
                break
        return contexts, metadata

    if mode != "doc_window":
        raise ValueError(f"unknown context mode: {mode}")

    chunks_by_id = {chunk.get("chunk_id"): chunk for chunk in chunks}
    by_doc: Dict[str, List[Dict]] = defaultdict(list)
    for chunk in chunks:
        doc_id = chunk.get("doc_id")
        if doc_id:
            by_doc[doc_id].append(chunk)
    for doc_chunks in by_doc.values():
        doc_chunks.sort(key=_sort_key)

    for result in results:
        hit = chunks_by_id.get(result.get("chunk_id"), result)
        doc_id = hit.get("doc_id")
        doc_chunks = by_doc.get(doc_id) if doc_id else None
        if not doc_chunks:
            if not _append_with_budget(contexts, metadata, hit, seen, max_context_chars):
                break
            continue

        try:
            hit_index = next(
                index for index, chunk in enumerate(doc_chunks)
                if chunk.get("chunk_id") == hit.get("chunk_id")
            )
        except StopIteration:
            if not _append_with_budget(contexts, metadata, hit, seen, max_context_chars):
                break
            continue

        left = max(0, hit_index - int(neighbor_window))
        right = min(len(doc_chunks), hit_index + int(neighbor_window) + 1)
        for chunk in doc_chunks[left:right]:
            if not _append_with_budget(contexts, metadata, chunk, seen, max_context_chars):
                return contexts, metadata

    return contexts, metadata
