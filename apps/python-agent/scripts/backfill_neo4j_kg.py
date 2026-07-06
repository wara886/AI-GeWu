#!/usr/bin/env python3
"""Backfill Neo4j GraphRAG entities/relations from PostgreSQL RAG chunks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
PYTHON_AGENT_ROOT = SCRIPT_PATH.parents[1]
if str(PYTHON_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AGENT_ROOT))

os.environ.setdefault("FRONTEND_DIR", str(PYTHON_AGENT_ROOT / "frontend"))

from config.config import default_config  # noqa: E402
from internal.infra.infra import Infrastructure  # noqa: E402
from internal.llm.llm import Client as LLMClient  # noqa: E402
from internal.rag.kg import KGStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--no-llm", action="store_true", help="Use deterministic rule extraction only.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = default_config()
    inf = Infrastructure(cfg)
    try:
        llm = None if args.no_llm else LLMClient(cfg)
        kg = KGStore(inf, cfg, None if llm is None else lambda system, user: llm.chat([kg_message(user)], system_prompt=system))
        rows = list(inf.iter_rag_chunks_for_backfill(limit=args.limit, offset=args.offset, missing_parent_only=False))
        indexed = 0
        if not args.dry_run and kg.available():
            for i in range(0, len(rows), max(1, args.batch_size)):
                batch = rows[i : i + args.batch_size]
                # index_document accepts mixed doc ids; doc_hash is only fallback metadata on relationships.
                kg.index_document("backfill", batch)
                indexed += len(batch)
        print(json.dumps({
            "rows_loaded": len(rows),
            "rows_indexed": indexed,
            "neo4j_available": kg.available(),
            "dry_run": bool(args.dry_run),
            "llm_extraction": bool(llm is not None),
        }, ensure_ascii=False, indent=2))
    finally:
        inf.close()


def kg_message(content: str):
    from internal.llm.llm import Message

    return Message(role="user", content=content)


if __name__ == "__main__":
    main()
