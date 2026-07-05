#!/usr/bin/env python3
"""Import benchmark FAISS embeddings into product Milvus collection."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List


SCRIPT_PATH = Path(__file__).resolve()
PYTHON_AGENT_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = PYTHON_AGENT_ROOT.parents[1]
if str(PYTHON_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AGENT_ROOT))

os.environ.setdefault("FRONTEND_DIR", str(PYTHON_AGENT_ROOT / "frontend"))

from config.config import default_config  # noqa: E402
from internal.infra.infra import Infrastructure  # noqa: E402


def _load_chunks(path: Path) -> List[dict]:
    chunks: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def _pg_rows_by_external_id(inf: Infrastructure, chunk_ids: List[str]) -> Dict[str, dict]:
    if inf.ready.postgresql != "connected" or inf._pg is None:
        raise RuntimeError("PostgreSQL 未连接，无法读取 rag_chunks")
    rows: Dict[str, dict] = {}
    with inf._pg.cursor() as cur:
        for start in range(0, len(chunk_ids), 1000):
            batch = chunk_ids[start : start + 1000]
            cur.execute(
                """SELECT id, external_chunk_id, content, doc_id, title, source_path,
                          source_url, language, domain, chunk_idx
                   FROM rag_chunks
                   WHERE external_chunk_id = ANY(%s)""",
                (batch,),
            )
            for (
                pg_id,
                external_chunk_id,
                content,
                doc_id,
                title,
                source_path,
                source_url,
                language,
                domain,
                chunk_idx,
            ) in cur.fetchall():
                rows[str(external_chunk_id)] = {
                    "pg_id": int(pg_id),
                    "external_chunk_id": external_chunk_id,
                    "content": content,
                    "doc_id": doc_id,
                    "title": title,
                    "source_path": source_path,
                    "source_url": source_url,
                    "language": language,
                    "domain": domain,
                    "chunk_idx": chunk_idx,
                }
    return rows


def _batches(total: int, batch_size: int) -> Iterable[range]:
    for start in range(0, total, batch_size):
        yield range(start, min(start + batch_size, total))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--faiss-index", default=str(REPO_ROOT / "benchmarks/rag-benchmark/data/indexes/bge.faiss"))
    parser.add_argument("--chunks", default=str(REPO_ROOT / "benchmarks/rag-benchmark/data/chunks/chunks.jsonl"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    import faiss

    chunks = _load_chunks(Path(args.chunks))
    if args.limit > 0:
        chunks = chunks[: args.limit]
    index = faiss.read_index(str(Path(args.faiss_index)))
    if index.ntotal < len(chunks):
        raise RuntimeError(f"FAISS 向量数不足: index={index.ntotal}, chunks={len(chunks)}")

    cfg = default_config()
    inf = Infrastructure(cfg)
    try:
        if inf.ready.milvus != "connected":
            raise RuntimeError("Milvus 未连接，无法写入 rag_embeddings")
        chunk_ids = [str(chunk.get("chunk_id") or "") for chunk in chunks]
        rows_by_id = _pg_rows_by_external_id(inf, chunk_ids)
        missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in rows_by_id]
        if missing:
            raise RuntimeError(f"PostgreSQL 缺少 {len(missing)} 个 chunk_id，示例: {missing[:5]}")
        if args.recreate and not args.dry_run:
            inf.recreate_rag_embedding_collection()

        inserted = 0
        batch_size = max(1, int(args.batch_size or 512))
        for indexes in _batches(len(chunks), batch_size):
            metadata_rows: List[dict] = []
            pg_ids: List[int] = []
            contents: List[str] = []
            embeddings: List[List[float]] = []
            for i in indexes:
                chunk_id = chunk_ids[i]
                meta = rows_by_id[chunk_id]
                vector = index.reconstruct(i).astype("float32").tolist()
                metadata_rows.append(meta)
                pg_ids.append(int(meta["pg_id"]))
                contents.append(str(meta.get("content") or chunks[i].get("text") or ""))
                embeddings.append(vector)
            if not args.dry_run:
                inf.insert_rag_chunks(pg_ids, contents, embeddings, metadata_rows=metadata_rows)
            inserted += len(pg_ids)
            if inserted % max(batch_size, 512) == 0 or inserted == len(chunks):
                print(json.dumps({"scanned": inserted, "milvus_inserted": 0 if args.dry_run else inserted}, ensure_ascii=False), flush=True)

        print(json.dumps({
            "chunks": len(chunks),
            "milvus_inserted": 0 if args.dry_run else inserted,
            "dry_run": bool(args.dry_run),
            "faiss_index": str(args.faiss_index),
            "chunks_path": str(args.chunks),
            "batch_size": batch_size,
        }, ensure_ascii=False, indent=2))
    finally:
        inf.close()


if __name__ == "__main__":
    main()
