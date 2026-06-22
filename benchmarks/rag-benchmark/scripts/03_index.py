#!/usr/bin/env python3
"""Step 3: build hash-bound BM25 and FAISS indexes."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_artifacts import artifact_is_current, write_artifact_manifest
from benchmark_data import load_chunks
from config import load_config


def create_embedder(name: str, cfg: dict):
    from retrieval.embedders import (
        BGEEmbedder,
        DoubaoEmbedder,
        IsolatedEmbedder,
        M3EEmbedder,
    )

    if name == "doubao":
        return DoubaoEmbedder(
            api_base=cfg.get("api_base", ""),
            api_key=cfg.get("api_key", ""),
            endpoint_id=cfg.get("endpoint_id", ""),
            dimension=cfg.get("dimension", 2048),
        )
    if name == "bge":
        if cfg.get("isolate_process", False):
            return IsolatedEmbedder("bge", cfg)
        return BGEEmbedder(
            model_name=cfg.get("model_name", "BAAI/bge-m3"),
            device=cfg.get("device", "auto"),
            hf_mirror=cfg.get("hf_mirror", ""),
        )
    if name == "m3e":
        if cfg.get("isolate_process", False):
            return IsolatedEmbedder("m3e", cfg)
        return M3EEmbedder(model_name=cfg.get("model_name", "moka-ai/m3e-large"))
    raise ValueError(f"Unknown embedder: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Build one enabled dense model")
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = load_config()
    project_root = Path(__file__).resolve().parent.parent
    chunks_path = project_root / "data/chunks/chunks.jsonl"
    index_dir = project_root / "data/indexes"
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(chunks_path, formal=True)

    print("=" * 60)
    print("Step 3: Build Hash-Bound Indexes")
    print("=" * 60)
    print(f"Loaded {len(chunks)} formal chunks")

    from retrieval.indexing import build_bm25_corpus, build_faiss_index

    bm25_path = index_dir / "bm25.pkl"
    if args.force or not artifact_is_current(bm25_path, chunks_path):
        build_bm25_corpus(chunks, str(bm25_path), {})
        write_artifact_manifest(
            bm25_path,
            chunks_path,
            artifact_type="bm25",
            metadata={"tokenizer": "mixed-v1", "chunk_count": len(chunks)},
        )
    else:
        print(f"BM25 index is current: {bm25_path}")

    if args.bm25_only:
        return

    models = config.embedding_models
    if args.model:
        if args.model not in models:
            raise SystemExit(f"Model {args.model!r} is not enabled in config/settings.yaml")
        models = {args.model: models[args.model]}

    for name, cfg in models.items():
        index_path = index_dir / f"{name}.faiss"
        if not args.force and artifact_is_current(index_path, chunks_path):
            print(f"FAISS index is current: {index_path}")
            continue
        if name == "doubao" and (
            not cfg.get("api_key") or "${" in cfg.get("api_key", "")
        ):
            print(f"Skipping {name}: API key is not configured")
            continue
        embedder = create_embedder(name, cfg)
        index = build_faiss_index(
            chunks=chunks,
            embedder=embedder,
            index_path=str(index_path),
            chunk_id_to_idx={},
        )
        write_artifact_manifest(
            index_path,
            chunks_path,
            artifact_type="faiss",
            metadata={
                "model_id": cfg.get("model_name") or cfg.get("endpoint_id") or name,
                "dimension": embedder.dimension,
                "vectors": index.ntotal,
            },
        )


if __name__ == "__main__":
    main()
