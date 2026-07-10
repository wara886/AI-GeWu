#!/usr/bin/env python3
"""Backfill meta tags for existing RAG chunks without re-chunking or re-embedding."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict


SCRIPT_PATH = Path(__file__).resolve()
PYTHON_AGENT_ROOT = SCRIPT_PATH.parents[1]
if str(PYTHON_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AGENT_ROOT))

os.environ.setdefault("FRONTEND_DIR", str(PYTHON_AGENT_ROOT / "frontend"))

from config.config import default_config  # noqa: E402
from internal.infra.infra import Infrastructure  # noqa: E402
from internal.rag.meta_tags import classify_meta_tags  # noqa: E402


def merge_metadata(existing: Dict, patch: Dict) -> Dict:
    merged = dict(existing or {})
    for key, value in patch.items():
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            current = merged.get(key) if isinstance(merged.get(key), list) else []
            merged[key] = list(dict.fromkeys([*current, *value]))
        elif key not in merged or merged.get(key) in (None, "", [], {}):
            merged[key] = value
        elif key == "evidence_shape" and merged.get(key) in ("general", "unknown"):
            merged[key] = value
    merged["meta_tags_version"] = "v1"
    return merged


def classify_row(row: Dict) -> Dict:
    prompt = "\n".join(
        str(row.get(field) or "")
        for field in ("title", "source_path", "domain", "content")
    )[:2200]
    route = classify_meta_tags(prompt)
    patch = route.to_dict()
    if row.get("domain") and row.get("domain") not in patch.get("domains", []):
        patch.setdefault("domains", []).insert(0, row.get("domain"))
    lower = str(row.get("content") or "").lower()
    if "match" in lower and "return" in lower and ("-[" in lower or "relationship" in lower):
        patch["evidence_shape"] = "example"
        terms = patch.setdefault("terms", [])
        for term in ("MATCH", "RETURN", "relationship pattern"):
            if term not in terms:
                terms.append(term)
    return patch


def update_metadata(inf: Infrastructure, row: Dict, metadata: Dict) -> bool:
    if not inf._pg:
        return False
    try:
        with inf._pg.cursor() as cur:
            cur.execute(
                "UPDATE rag_chunks SET metadata = %s WHERE id = %s",
                (json.dumps(metadata, ensure_ascii=False), int(row["pg_id"])),
            )
        return True
    except Exception as exc:
        print(f"WARN update metadata failed pg_id={row.get('pg_id')}: {exc}", file=sys.stderr)
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--update-es", action="store_true")
    args = parser.parse_args()

    cfg = default_config()
    inf = Infrastructure(cfg)
    scanned = 0
    updated = 0
    es_updated = 0
    try:
        for row in inf.iter_rag_chunks_for_backfill(limit=args.limit, offset=args.offset):
            scanned += 1
            patch = classify_row(row)
            metadata = merge_metadata(row.get("metadata") or {}, patch)
            if args.dry_run:
                updated += 1
                continue
            if update_metadata(inf, row, metadata):
                updated += 1
                if args.update_es:
                    inf.index_rag_chunk(
                        int(row["pg_id"]),
                        str(row.get("content") or ""),
                        str(row.get("doc_id") or ""),
                        int(row.get("chunk_idx") or 0),
                        external_chunk_id=str(row.get("external_chunk_id") or ""),
                        doc_id=str(row.get("doc_id") or ""),
                        title=str(row.get("title") or ""),
                        source_path=str(row.get("source_path") or ""),
                        source_url=str(row.get("source_url") or ""),
                        language=str(row.get("language") or ""),
                        domain=str(row.get("domain") or ""),
                    )
                    es_updated += 1
        print(json.dumps({
            "scanned": scanned,
            "metadata_updated": updated,
            "es_updated": es_updated,
            "dry_run": bool(args.dry_run),
        }, ensure_ascii=False, indent=2))
    finally:
        inf.close()


if __name__ == "__main__":
    main()
