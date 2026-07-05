#!/usr/bin/env python3
"""Backfill existing PostgreSQL RAG chunks into Milvus with local/API embeddings."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable, List, Tuple


SCRIPT_PATH = Path(__file__).resolve()
PYTHON_AGENT_ROOT = SCRIPT_PATH.parents[1]
if str(PYTHON_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AGENT_ROOT))

os.environ.setdefault("FRONTEND_DIR", str(PYTHON_AGENT_ROOT / "frontend"))

from config.config import default_config  # noqa: E402
from internal.infra.infra import Infrastructure  # noqa: E402
from internal.llm.llm import Client as LLMClient  # noqa: E402


def iter_chunks(inf: Infrastructure, limit: int = 0) -> Iterable[Tuple[int, str, dict]]:
    if inf.ready.postgresql != "connected" or inf._pg is None:
        raise RuntimeError("PostgreSQL 未连接，无法读取 rag_chunks")

    sql = """
        SELECT DISTINCT ON (COALESCE(NULLIF(external_chunk_id, ''), id::text))
               id, content, external_chunk_id, doc_id, title, source_path,
               source_url, language, domain, chunk_idx, parent_content, parent_chunk_idx
        FROM rag_chunks
        WHERE content IS NOT NULL AND content <> ''
          AND NULLIF(external_chunk_id, '') IS NOT NULL
        ORDER BY COALESCE(NULLIF(external_chunk_id, ''), id::text), id
    """
    params: tuple = ()
    if limit > 0:
        sql += " LIMIT %s"
        params = (limit,)

    with inf._pg.cursor() as cur:
        cur.execute(sql, params)
        for (
            pg_id,
            content,
            external_chunk_id,
            doc_id,
            title,
            source_path,
            source_url,
            language,
            domain,
            chunk_idx,
            parent_content,
            parent_chunk_idx,
        ) in cur.fetchall():
            yield int(pg_id), str(content), {
                "external_chunk_id": external_chunk_id,
                "doc_id": doc_id,
                "title": title,
                "source_path": source_path,
                "source_url": source_url,
                "language": language,
                "domain": domain,
                "chunk_idx": chunk_idx,
                "parent_content": parent_content,
                "parent_chunk_idx": parent_chunk_idx,
            }


def flush_batch(
    inf: Infrastructure,
    llm: LLMClient,
    rows: List[Tuple[int, str, dict]],
    *,
    dry_run: bool,
    skip_delete: bool = False,
) -> int:
    if not rows:
        return 0

    pg_ids = [row[0] for row in rows]
    contents = [row[1] for row in rows]
    metadata_rows = [row[2] for row in rows]
    if dry_run:
        return len(rows)

    llm_cfg = getattr(llm, "cfg", None)
    if llm_cfg is not None and getattr(llm_cfg, "embedding_provider", "") == "local":
        if llm._local_embedder is None:
            from internal.llm.local_embedding import LocalBGEEmbedder

            llm._local_embedder = LocalBGEEmbedder(
                model_path=llm_cfg.embedding_model_path,
                device=llm_cfg.embedding_device,
                batch_size=llm_cfg.embedding_batch_size,
            )
        embeddings = llm._local_embedder.embed_documents(contents)
    else:
        embeddings = [llm.embed(content, purpose="document") for content in contents]
    expected_dim = int(inf.cfg.rag_milvus_dim or 1024)
    bad_dims = [len(vec) for vec in embeddings if len(vec) != expected_dim]
    if bad_dims:
        raise RuntimeError(f"embedding 维度不匹配，期望 {expected_dim}，实际包含 {bad_dims[:5]}")

    if not skip_delete:
        inf.delete_rag_chunks_from_milvus(pg_ids)
    inf.insert_rag_chunks(pg_ids, contents, embeddings, metadata_rows=metadata_rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--recreate", action="store_true", help="drop and recreate rag_embeddings before backfill")
    args = parser.parse_args()

    cfg = default_config()
    if args.batch_size > 0:
        cfg.embedding_batch_size = args.batch_size

    inf = Infrastructure(cfg)
    try:
        if inf.ready.milvus != "connected":
            raise RuntimeError("Milvus 未连接，无法写入 rag_embeddings")
        if not cfg.is_real_embedding():
            raise RuntimeError("未配置真实 embedding，请设置 local provider 或 API key")
        recreated = bool(args.recreate and not args.dry_run)
        if recreated:
            inf.recreate_rag_embedding_collection()

        llm = LLMClient(cfg)
        batch_size = max(1, int(args.batch_size or cfg.embedding_batch_size or 8))
        scanned = 0
        inserted = 0
        last_reported = 0
        batch: List[Tuple[int, str, dict]] = []
        for row in iter_chunks(inf, limit=args.limit):
            scanned += 1
            batch.append(row)
            if len(batch) >= batch_size:
                inserted += flush_batch(inf, llm, batch, dry_run=args.dry_run, skip_delete=recreated)
                if inserted and inserted - last_reported >= 512:
                    print(json.dumps({"scanned": scanned, "milvus_inserted": inserted}, ensure_ascii=False), flush=True)
                    last_reported = inserted
                batch = []
        inserted += flush_batch(inf, llm, batch, dry_run=args.dry_run, skip_delete=recreated)

        print(json.dumps({
            "scanned": scanned,
            "milvus_inserted": 0 if args.dry_run else inserted,
            "dry_run": bool(args.dry_run),
            "embedding_provider": cfg.embedding_provider,
            "embedding_model": cfg.embedding_model,
            "embedding_model_path": cfg.embedding_model_path,
            "batch_size": batch_size,
        }, ensure_ascii=False, indent=2))
    finally:
        inf.close()


if __name__ == "__main__":
    main()
