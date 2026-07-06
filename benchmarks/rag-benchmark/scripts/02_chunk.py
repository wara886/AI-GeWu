#!/usr/bin/env python3
"""Step 2: chunk canonical formal documents while preserving provenance."""

from __future__ import annotations

import os
import sys
import argparse
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_data import ChunkRecord, load_documents, write_jsonl
from config import load_config
from retrieval.chunker import chunk_all_documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--enable-parent-sections", action="store_true")
    parser.add_argument("--parent-chunk-size", type=int)
    parser.add_argument("--parent-chunk-overlap", type=int)
    args = parser.parse_args()

    config = load_config()
    project_root = Path(__file__).resolve().parent.parent
    documents_path = project_root / "data/corpus/documents.jsonl"
    chunks_path = project_root / "data/chunks/chunks.jsonl"

    print("=" * 60)
    print("Step 2: Chunk Formal Documents")
    print("=" * 60)
    if not documents_path.exists():
        raise SystemExit(
            f"Formal documents not found: {documents_path}. "
            "Run scripts/01_collect_official.py first."
        )

    documents = load_documents(documents_path, formal=True)
    chunks = chunk_all_documents(
        documents=documents,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        parent_sections=args.enable_parent_sections,
        parent_chunk_size=args.parent_chunk_size or config.parent_chunk_size,
        parent_chunk_overlap=args.parent_chunk_overlap or config.parent_chunk_overlap,
    )
    canonical = [
        ChunkRecord.from_dict(chunk, formal=True).to_dict()
        for chunk in chunks
    ]
    write_jsonl(chunks_path, canonical)

    total_chars = sum(len(chunk["text"]) for chunk in canonical)
    domains = Counter(chunk["domain"] for chunk in canonical)
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(canonical)}")
    print(f"Average chunk length: {total_chars / max(1, len(canonical)):.1f}")
    print(f"Domains: {dict(sorted(domains.items()))}")
    print(f"Parent sections: {'enabled' if args.enable_parent_sections else 'disabled'}")
    if not 10000 <= len(canonical) <= 25000:
        print("WARNING: formal target is 10,000-25,000 chunks; release validation will fail.")


if __name__ == "__main__":
    main()
