"""Incremental import helpers for curated learning documents."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from internal.rag.meta_tags import classify_meta_tags
from internal.rag.chunk_metadata import logical_source_id, section_at


SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".adoc"}


@dataclass
class LearningChunk:
    content: str
    doc_id: str
    external_chunk_id: str
    title: str
    source_path: str
    source_url: str
    language: str
    domain: str
    chunk_idx: int
    parent_content: str
    parent_chunk_idx: int
    metadata: Dict


def stable_doc_id(source_path: str, title: str = "") -> str:
    base = re.sub(r"[^a-zA-Z0-9]+", "_", f"{source_path} {title}".strip().lower()).strip("_")
    digest = hashlib.sha1(f"{source_path}\n{title}".encode("utf-8")).hexdigest()[:12]
    prefix = base[:80].strip("_") or "learning_doc"
    return f"{prefix}_{digest}"


def document_title(path: Path, text: str) -> str:
    for line in text.splitlines():
        value = line.strip()
        if value.startswith("#"):
            return value.lstrip("#").strip() or path.stem
        if value:
            break
    return path.stem.replace("_", " ").replace("-", " ").strip() or path.stem


def clean_learning_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_learning_text(text: str, *, chunk_size: int = 900, overlap: int = 120) -> List[str]:
    text = clean_learning_text(text)
    if not text:
        return []
    blocks = re.split(r"(?=\n#{1,4}\s+)|\n\n+", text)
    chunks: List[str] = []
    current = ""
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if not current:
            current = block
            continue
        if len(current) + len(block) + 2 <= chunk_size:
            current = f"{current}\n\n{block}"
        else:
            chunks.extend(_split_large_block(current, chunk_size=chunk_size, overlap=overlap))
            current = block
    if current:
        chunks.extend(_split_large_block(current, chunk_size=chunk_size, overlap=overlap))
    return chunks


def _split_large_block(text: str, *, chunk_size: int, overlap: int) -> List[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    step = max(1, chunk_size - max(0, overlap))
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start += step
    return [item for item in chunks if item]


def build_parent_content(chunks: List[str], index: int, *, window: int = 1) -> str:
    start = max(0, index - window)
    end = min(len(chunks), index + window + 1)
    return "\n\n".join(chunks[start:end])


def learning_metadata(
    *,
    title: str,
    source_path: str,
    content: str,
    domain: str,
    tags: List[str],
    language: str,
) -> Dict:
    route = classify_meta_tags(f"{title}\n{source_path}\n{content[:1600]}")
    domains = list(dict.fromkeys([domain, *tags, *route.domains]))
    terms = list(dict.fromkeys([*tags, *route.terms]))[:24]
    evidence_shape = route.evidence_shape
    lower = content.lower()
    if "match" in lower and "return" in lower and ("-[" in lower or "relationship" in lower):
        evidence_shape = "example"
        for term in ("MATCH", "RETURN", "relationship pattern"):
            if term not in terms:
                terms.append(term)
    return {
        "domains": [item for item in domains if item],
        "query_type": route.query_type,
        "entity_type": route.entity_type,
        "evidence_shape": evidence_shape,
        "terms": terms,
        "language": language,
        "source_kind": "learning_doc",
    }


def iter_learning_files(source_dir: str | Path) -> Iterable[Path]:
    root = Path(source_dir)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def build_learning_chunks(
    source_dir: str | Path,
    *,
    domain: str,
    tags: Optional[List[str]] = None,
    language: str = "en",
    source_url_base: str = "",
    chunk_size: int = 900,
    overlap: int = 120,
) -> List[LearningChunk]:
    root = Path(source_dir)
    tags = tags or []
    output: List[LearningChunk] = []
    for path in iter_learning_files(root):
        raw = path.read_text(encoding="utf-8", errors="replace")
        text = clean_learning_text(raw)
        if not text:
            continue
        rel_path = str(path.relative_to(root)).replace("\\", "/")
        title = document_title(path, text)
        doc_id = stable_doc_id(rel_path, title)
        chunks = split_learning_text(text, chunk_size=chunk_size, overlap=overlap)
        source_url = f"{source_url_base.rstrip('/')}/{rel_path}" if source_url_base else ""
        search_cursor = 0
        for idx, chunk_text in enumerate(chunks):
            chunk_offset = text.find(chunk_text, search_cursor)
            if chunk_offset < 0:
                chunk_offset = max(0, text.find(chunk_text))
            search_cursor = max(search_cursor, chunk_offset + max(1, len(chunk_text) - overlap))
            content = format_learning_chunk_content(
                title=title,
                source_path=rel_path,
                source_url=source_url,
                language=language,
                domain=domain,
                text=chunk_text,
            )
            metadata = learning_metadata(
                title=title,
                source_path=rel_path,
                content=content,
                domain=domain,
                tags=tags,
                language=language,
            )
            metadata.update(section_at(text, chunk_offset, fallback_title=title))
            metadata["logical_source_id"] = logical_source_id(
                doc_id=doc_id,
                source_path=rel_path,
                source_url=source_url,
            )
            output.append(LearningChunk(
                content=content,
                doc_id=doc_id,
                external_chunk_id=f"{doc_id}_{idx:06d}",
                title=title,
                source_path=rel_path,
                source_url=source_url,
                language=language,
                domain=domain,
                chunk_idx=idx,
                parent_content=build_parent_content(chunks, idx),
                parent_chunk_idx=idx,
                metadata=metadata,
            ))
    return output


def format_learning_chunk_content(
    *,
    title: str,
    source_path: str,
    source_url: str,
    language: str,
    domain: str,
    text: str,
) -> str:
    parts = [f"Title: {title}", f"Source: {source_path}"]
    if source_url:
        parts.append(f"URL: {source_url}")
    if language or domain:
        parts.append(" / ".join(value for value in (language, domain) if value))
    return "\n".join(parts) + "\n\n" + text.strip()


def import_learning_chunks(chunks: List[LearningChunk], inf, *, llm=None, with_embeddings: bool = False, dry_run: bool = False) -> Dict:
    imported = 0
    skipped = 0
    embeddings_generated = 0
    milvus_inserted = 0
    kg_indexed = 0
    indexed_rows: List[dict] = []

    for chunk in chunks:
        embedding: List[float] = []
        if with_embeddings:
            if llm is None:
                raise ValueError("llm is required when with_embeddings=True")
            embedding = llm.embed(chunk.content, purpose="document")
            embeddings_generated += 1

        if dry_run:
            imported += 1
            continue

        pg_id = inf.save_rag_chunk(
            chunk.doc_id,
            chunk.chunk_idx,
            chunk.content,
            json.dumps(embedding, ensure_ascii=False),
            external_chunk_id=chunk.external_chunk_id,
            doc_id=chunk.doc_id,
            title=chunk.title,
            source_path=chunk.source_path,
            source_url=chunk.source_url,
            language=chunk.language,
            domain=chunk.domain,
            parent_content=chunk.parent_content,
            parent_chunk_idx=chunk.parent_chunk_idx,
            metadata_json=json.dumps(chunk.metadata, ensure_ascii=False),
        )
        if pg_id <= 0:
            skipped += 1
            continue

        row = {
            "pg_id": pg_id,
            "content": chunk.content,
            "chunk_idx": chunk.chunk_idx,
            "external_chunk_id": chunk.external_chunk_id,
            "doc_id": chunk.doc_id,
            "title": chunk.title,
            "source_path": chunk.source_path,
            "source_url": chunk.source_url,
            "language": chunk.language,
            "domain": chunk.domain,
            "parent_content": chunk.parent_content,
            "parent_chunk_idx": chunk.parent_chunk_idx,
            "metadata": chunk.metadata,
        }
        indexed_rows.append(row)

        inf.index_rag_chunk(
            pg_id,
            chunk.content,
            chunk.doc_id,
            chunk.chunk_idx,
            external_chunk_id=chunk.external_chunk_id,
            doc_id=chunk.doc_id,
            title=chunk.title,
            source_path=chunk.source_path,
            source_url=chunk.source_url,
            language=chunk.language,
            domain=chunk.domain,
            metadata=chunk.metadata,
        )

        if with_embeddings and embedding and getattr(inf.ready, "milvus", "") == "connected":
            inf.delete_rag_chunks_from_milvus([pg_id])
            inf.insert_rag_chunks([pg_id], [chunk.content], [embedding], metadata_rows=[row])
            milvus_inserted += 1
        imported += 1

    kg = getattr(inf, "kg", None)
    if kg and indexed_rows and not dry_run and kg.available():
        by_doc: Dict[str, List[dict]] = {}
        for row in indexed_rows:
            by_doc.setdefault(str(row.get("doc_id") or "learning"), []).append(row)
        for doc_id, rows in by_doc.items():
            kg.index_document(doc_id, rows)
            kg_indexed += len(rows)

    return {
        "chunks_built": len(chunks),
        "chunks_imported": imported,
        "chunks_skipped": skipped,
        "embeddings_generated": embeddings_generated,
        "milvus_inserted": milvus_inserted,
        "kg_indexed": kg_indexed,
        "dry_run": bool(dry_run),
        "with_embeddings": bool(with_embeddings),
    }
