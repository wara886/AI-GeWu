#!/usr/bin/env python3
"""Run one dense query through the process-isolated local embedder."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_artifacts import assert_artifact_current
from benchmark_data import load_chunks
from config import load_config
from retrieval.dense import DenseRetriever
from retrieval.embedders import IsolatedEmbedder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "query",
        nargs="?",
        default="RRF 如何融合向量检索和 BM25 排名？",
    )
    parser.add_argument("--model", default="bge")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    chunks_path = root / "data/chunks/chunks.jsonl"
    index_path = root / f"data/indexes/{args.model}.faiss"
    assert_artifact_current(index_path, chunks_path)
    chunks = load_chunks(chunks_path, formal=True)
    cfg = load_config().embedding_models[args.model]
    embedder = IsolatedEmbedder(args.model, cfg)

    import faiss

    retriever = DenseRetriever(
        faiss.read_index(str(index_path)),
        embedder,
        chunks,
        {chunk["chunk_id"]: index for index, chunk in enumerate(chunks)},
    )
    try:
        for result in retriever.search(args.query, top_k=args.top_k):
            print(
                f"{result['rank']}\t{result['source']}\t"
                f"{result['score']:.4f}\t{result['chunk_id']}"
            )
    finally:
        embedder.close()


if __name__ == "__main__":
    main()
