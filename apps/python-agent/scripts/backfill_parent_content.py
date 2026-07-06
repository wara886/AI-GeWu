#!/usr/bin/env python3
"""Backfill parent_content for existing benchmark/product RAG chunks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


SCRIPT_PATH = Path(__file__).resolve()
PYTHON_AGENT_ROOT = SCRIPT_PATH.parents[1]
if str(PYTHON_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AGENT_ROOT))

os.environ.setdefault("FRONTEND_DIR", str(PYTHON_AGENT_ROOT / "frontend"))

from config.config import default_config  # noqa: E402
from internal.infra.infra import Infrastructure  # noqa: E402


def build_updates(rows: List[dict], parent_size: int, parent_overlap: int) -> List[dict]:
    by_doc: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        doc_id = str(row.get("doc_id") or row.get("external_chunk_id") or "")
        if doc_id:
            by_doc[doc_id].append(row)

    updates: List[dict] = []
    step = max(1, parent_size - max(0, parent_overlap))
    for doc_rows in by_doc.values():
        doc_rows.sort(key=lambda item: (int(item.get("chunk_idx") or 0), int(item.get("pg_id") or 0)))
        for start in range(0, len(doc_rows), step):
            parent_idx = start // step
            group = doc_rows[start : start + parent_size]
            parent_content = "\n\n".join(str(item.get("content") or "") for item in group if item.get("content"))
            for item in group:
                if parent_content:
                    updates.append({
                        "pg_id": item.get("pg_id"),
                        "parent_content": parent_content,
                        "parent_chunk_idx": parent_idx,
                    })
    return updates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--parent-size", type=int, default=4, help="Number of existing child chunks per parent block.")
    parser.add_argument("--parent-overlap", type=int, default=1, help="Overlap in existing child chunks.")
    parser.add_argument("--all", action="store_true", help="Backfill all rows, not only rows missing parent_content.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = default_config()
    inf = Infrastructure(cfg)
    try:
        rows = list(
            inf.iter_rag_chunks_for_backfill(
                limit=args.limit,
                offset=args.offset,
                missing_parent_only=not args.all,
            )
        )
        updates = build_updates(rows, parent_size=args.parent_size, parent_overlap=args.parent_overlap)
        if args.dry_run:
            updated = 0
        else:
            updated = 0
            for i in range(0, len(updates), max(1, args.batch_size)):
                updated += inf.update_rag_parent_content(updates[i : i + args.batch_size])
        print(json.dumps({
            "rows_loaded": len(rows),
            "updates_prepared": len(updates),
            "rows_updated": updated,
            "dry_run": bool(args.dry_run),
            "missing_parent_only": not args.all,
        }, ensure_ascii=False, indent=2))
    finally:
        inf.close()


if __name__ == "__main__":
    main()
