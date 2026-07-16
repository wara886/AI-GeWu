"""Text chunker utilities for benchmark documents."""

import re
from typing import Any, Dict, List, Mapping


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", flags=re.MULTILINE)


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


def chunk_text_with_parent_sections(
    text: str,
    doc_id: str,
    *,
    chunk_size: int = 200,
    chunk_overlap: int = 50,
    parent_chunk_size: int = 1200,
    parent_chunk_overlap: int = 120,
    source: str = "",
    document: Mapping[str, Any] = None,
) -> List[Dict]:
    """Split text into child chunks annotated with heading-aware parent context."""
    document = dict(document or {})
    parents = _parent_sections(
        text,
        parent_chunk_size=parent_chunk_size,
        parent_chunk_overlap=parent_chunk_overlap,
        fallback_title=str(document.get("title") or ""),
    )
    chunks: List[Dict] = []
    for parent_idx, parent in enumerate(parents):
        child_chunks = chunk_text(
            text=parent["text"],
            doc_id=doc_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source=source,
            document=document,
        )
        for child_index, child in enumerate(child_chunks):
            metadata = dict(child.get("metadata") or {})
            child_start = int(metadata.get("chunk_start", 0) or 0)
            child_end = int(metadata.get("chunk_end", 0) or 0)
            metadata.update({
                "chunk_start": parent["start"] + child_start,
                "chunk_end": parent["start"] + child_end,
                "parent_chunk_idx": parent_idx,
                "parent_start": parent["start"],
                "parent_end": parent["end"],
                "parent_content": parent["text"],
                "section_title_path": parent["section_title_path"],
                "section_heading": parent["section_heading"],
            })
            child.update({
                "chunk_id": f"{doc_id}_{parent['start'] + child_start:06d}",
                "parent_content": parent["text"],
                "parent_chunk_idx": parent_idx,
                "section_title_path": parent["section_title_path"],
                "section_heading": parent["section_heading"],
                "metadata": metadata,
            })
            chunks.append(child)
    chunks.sort(key=lambda item: item["metadata"]["chunk_start"])
    return chunks


def chunk_all_documents(
    documents: List[Dict],
    chunk_size: int = 200,
    chunk_overlap: int = 50,
    *,
    parent_sections: bool = False,
    parent_chunk_size: int = 1200,
    parent_chunk_overlap: int = 120,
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
        if parent_sections:
            chunks = chunk_text_with_parent_sections(
                text=doc["text"],
                doc_id=doc["doc_id"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                parent_chunk_size=parent_chunk_size,
                parent_chunk_overlap=parent_chunk_overlap,
                source=doc.get("source", ""),
                document=doc,
            )
        else:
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


def enrich_flat_chunks_with_parent_sections(
    chunks: List[Dict],
    documents: List[Dict],
    *,
    parent_chunk_size: int = 1200,
    parent_chunk_overlap: int = 120,
) -> List[Dict]:
    """Annotate existing flat chunks with parent/heading context without changing IDs or text.

    This is intended for frozen corpora whose qrels and indexes already reference
    flat chunk IDs. Parent sections are derived in memory from canonical documents,
    so vector order, chunk IDs, and benchmark labels remain unchanged.
    """
    documents_by_id = {str(document.get("doc_id") or ""): document for document in documents}
    parents_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    enriched: List[Dict] = []
    for chunk in chunks:
        row = dict(chunk)
        metadata = dict(row.get("metadata") or {})
        doc_id = str(row.get("doc_id") or "")
        document = documents_by_id.get(doc_id)
        if document is None:
            enriched.append(row)
            continue
        parents = parents_by_doc.get(doc_id)
        if parents is None:
            parents = _parent_sections(
                str(document.get("text") or ""),
                parent_chunk_size=parent_chunk_size,
                parent_chunk_overlap=parent_chunk_overlap,
                fallback_title=str(document.get("title") or ""),
            )
            parents_by_doc[doc_id] = parents
        start = int(metadata.get("chunk_start", 0) or 0)
        end = int(metadata.get("chunk_end", start + len(str(row.get("text") or ""))) or start)
        matches = []
        for parent_idx, parent in enumerate(parents):
            overlap = max(0, min(end, int(parent["end"])) - max(start, int(parent["start"])))
            if overlap:
                matches.append((overlap, -abs(start - int(parent["start"])), parent_idx, parent))
        if not matches:
            enriched.append(row)
            continue
        _overlap, _distance, parent_idx, parent = max(matches, key=lambda item: (item[0], item[1], -item[2]))
        metadata.update({
            "parent_chunk_idx": parent_idx,
            "parent_start": parent["start"],
            "parent_end": parent["end"],
            "parent_content": parent["text"],
            "section_title_path": parent["section_title_path"],
            "section_heading": parent["section_heading"],
        })
        row.update({
            "parent_content": parent["text"],
            "parent_chunk_idx": parent_idx,
            "section_title_path": parent["section_title_path"],
            "section_heading": parent["section_heading"],
            "metadata": metadata,
        })
        enriched.append(row)
    return enriched


def _parent_sections(
    text: str,
    *,
    parent_chunk_size: int,
    parent_chunk_overlap: int,
    fallback_title: str = "",
) -> List[Dict[str, Any]]:
    heading_ranges = _heading_ranges(text, fallback_title=fallback_title)
    parents: List[Dict[str, Any]] = []
    for section in heading_ranges:
        section_text = section["text"]
        if len(section_text) <= parent_chunk_size:
            parents.append(section)
            continue
        for part_start, part_end in _window_ranges(
            len(section_text),
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
        ):
            part_text = section_text[part_start:part_end]
            if part_text.strip():
                parent = dict(section)
                parent.update({
                    "start": section["start"] + part_start,
                    "end": section["start"] + part_end,
                    "text": part_text,
                })
                parents.append(parent)
    if not parents and text.strip():
        parents.append({
            "start": 0,
            "end": len(text),
            "text": text,
            "section_title_path": [fallback_title] if fallback_title else [],
            "section_heading": fallback_title,
        })
    return parents


def _heading_ranges(text: str, *, fallback_title: str = "") -> List[Dict[str, Any]]:
    headings: List[Dict[str, Any]] = []
    stack: List[str] = []
    for match in HEADING_RE.finditer(text):
        level = len(match.group(1))
        title = re.sub(r"[`*_]", "", match.group(2)).strip()
        stack = stack[: level - 1]
        stack.append(title)
        headings.append({
            "start": match.start(),
            "level": level,
            "title": title,
            "path": list(stack),
        })

    if not headings:
        return [{
            "start": 0,
            "end": len(text),
            "text": text,
            "section_title_path": [fallback_title] if fallback_title else [],
            "section_heading": fallback_title,
        }]

    ranges: List[Dict[str, Any]] = []
    if headings[0]["start"] > 0 and text[: headings[0]["start"]].strip():
        ranges.append({
            "start": 0,
            "end": headings[0]["start"],
            "text": text[: headings[0]["start"]],
            "section_title_path": [fallback_title] if fallback_title else [],
            "section_heading": fallback_title,
        })
    for index, heading in enumerate(headings):
        end = headings[index + 1]["start"] if index + 1 < len(headings) else len(text)
        section_text = text[heading["start"]:end]
        if not section_text.strip():
            continue
        ranges.append({
            "start": heading["start"],
            "end": end,
            "text": section_text,
            "section_title_path": heading["path"],
            "section_heading": heading["title"],
        })
    return ranges


def _window_ranges(length: int, *, chunk_size: int, chunk_overlap: int) -> List[tuple[int, int]]:
    step = chunk_size - chunk_overlap
    if step <= 0:
        raise ValueError("parent_chunk_size must be > parent_chunk_overlap")
    ranges: List[tuple[int, int]] = []
    for start in range(0, max(length, 1), step):
        if start > 0 and start + chunk_overlap >= length:
            break
        end = min(start + chunk_size, length)
        ranges.append((start, end))
    return ranges
