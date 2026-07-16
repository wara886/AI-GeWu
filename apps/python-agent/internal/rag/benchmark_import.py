"""Import benchmark chunks into the product RAG store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from internal.rag.chunk_metadata import logical_source_id


def iter_jsonl(path: str | Path) -> Iterable[Dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def benchmark_chunk_index(chunk: Dict) -> int:
    metadata = chunk.get("metadata") or {}
    for value in (metadata.get("chunk_start"), metadata.get("chunk_index")):
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    chunk_id = str(chunk.get("chunk_id") or "")
    suffix = chunk_id.rsplit("_", 1)[-1]
    try:
        return int(suffix)
    except ValueError:
        return 0


def format_benchmark_chunk_content(chunk: Dict) -> str:
    parts = []
    if chunk.get("title"):
        parts.append(f"Title: {chunk['title']}")
    if chunk.get("source_path"):
        parts.append(f"Source: {chunk['source_path']}")
    if chunk.get("source_url"):
        parts.append(f"URL: {chunk['source_url']}")
    if chunk.get("language") or chunk.get("domain"):
        parts.append(
            " / ".join(
                str(value)
                for value in (chunk.get("language"), chunk.get("domain"))
                if value
            )
        )
    text = str(chunk.get("text") or chunk.get("content") or "").strip()
    if parts:
        return "\n".join(parts) + "\n\n" + text
    return text


def _with_parent_content(chunks: List[Dict], parent_size: int = 4, parent_overlap: int = 1) -> List[Dict]:
    by_doc: Dict[str, List[Dict]] = {}
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id") or chunk.get("chunk_id") or "")
        by_doc.setdefault(doc_id, []).append(chunk)
    step = max(1, parent_size - max(0, parent_overlap))
    for doc_chunks in by_doc.values():
        doc_chunks.sort(key=benchmark_chunk_index)
        for start in range(0, len(doc_chunks), step):
            parent_idx = start // step
            group = doc_chunks[start : start + parent_size]
            parent_content = "\n\n".join(format_benchmark_chunk_content(item) for item in group)
            for item in group:
                item.setdefault("parent_content", parent_content)
                item.setdefault("parent_chunk_idx", parent_idx)
    return chunks


def import_benchmark_chunks(
    chunks_path: str | Path,
    inf,
    *,
    llm=None,
    with_embeddings: bool = False,
    limit: int = 0,
) -> Dict:
    """Import formal benchmark chunks into PG/ES, with optional Milvus vectors."""
    chunks_path = Path(chunks_path)
    imported = 0
    skipped = 0
    embedded = 0
    milvus_inserted = 0

    chunks = list(iter_jsonl(chunks_path))
    if limit:
        chunks = chunks[:limit]
    chunks = _with_parent_content(chunks)

    for chunk in chunks:
        if limit and imported >= limit:
            break

        content = format_benchmark_chunk_content(chunk)
        if not content:
            skipped += 1
            continue

        embedding = []
        if with_embeddings:
            if llm is None:
                raise ValueError("llm is required when with_embeddings=True")
            embedding = llm.embed(content)
            embedded += 1

        doc_hash = str(chunk.get("doc_id") or chunk.get("content_sha256") or "benchmark")
        chunk_idx = benchmark_chunk_index(chunk)
        metadata = dict(chunk.get("metadata") or {})
        metadata.setdefault("section_title_path", chunk.get("section_title_path") or ([chunk.get("title")] if chunk.get("title") else []))
        metadata.setdefault("section_heading", chunk.get("section_heading") or chunk.get("title") or "")
        metadata["logical_source_id"] = logical_source_id(
            doc_id=str(chunk.get("doc_id") or ""),
            source_path=str(chunk.get("source_path") or ""),
            source_url=str(chunk.get("source_url") or ""),
            repo_url=str(chunk.get("repo_url") or ""),
        )
        metadata_json = json.dumps(metadata, ensure_ascii=False)
        embedding_json = json.dumps(embedding, ensure_ascii=False)

        pg_id = inf.save_rag_chunk(
            doc_hash,
            chunk_idx,
            content,
            embedding_json,
            external_chunk_id=str(chunk.get("chunk_id") or ""),
            doc_id=str(chunk.get("doc_id") or ""),
            title=str(chunk.get("title") or ""),
            source_path=str(chunk.get("source_path") or ""),
            source_url=str(chunk.get("source_url") or ""),
            language=str(chunk.get("language") or ""),
            domain=str(chunk.get("domain") or ""),
            parent_content=str(chunk.get("parent_text") or chunk.get("parent_content") or ""),
            parent_chunk_idx=chunk.get("parent_chunk_idx"),
            metadata_json=metadata_json,
        )
        if pg_id <= 0:
            skipped += 1
            continue

        inf.index_rag_chunk(
            pg_id,
            content,
            doc_hash,
            chunk_idx,
            external_chunk_id=str(chunk.get("chunk_id") or ""),
            doc_id=str(chunk.get("doc_id") or ""),
            title=str(chunk.get("title") or ""),
            source_path=str(chunk.get("source_path") or ""),
            source_url=str(chunk.get("source_url") or ""),
            language=str(chunk.get("language") or ""),
            domain=str(chunk.get("domain") or ""),
            metadata=metadata,
        )

        if (
            with_embeddings
            and embedding
            and getattr(inf.ready, "milvus", "") == "connected"
        ):
            inf.insert_rag_chunks([pg_id], [content], [embedding])
            milvus_inserted += 1

        imported += 1

    summary = {
        "chunks_path": str(chunks_path),
        "chunks_imported": imported,
        "chunks_skipped": skipped,
        "embeddings_generated": embedded,
        "milvus_inserted": milvus_inserted,
        "with_embeddings": bool(with_embeddings),
    }
    try:
        inf.publish_event("rag.import_benchmark", json.dumps(summary, ensure_ascii=False))
    except Exception:
        pass
    return summary
