#!/usr/bin/env python3
"""Import benchmark chunks into the product RAG store."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
PYTHON_AGENT_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[3]
if str(PYTHON_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_AGENT_ROOT))

os.environ.setdefault("FRONTEND_DIR", str(PYTHON_AGENT_ROOT / "frontend"))

from config.config import default_config  # noqa: E402
from internal.infra.infra import Infrastructure  # noqa: E402
from internal.llm.llm import Client as LLMClient  # noqa: E402
from internal.rag.benchmark_import import import_benchmark_chunks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--chunks",
        default=str(REPO_ROOT / "benchmarks/rag-benchmark/data/chunks/chunks.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Generate embeddings and insert Milvus vectors. Off by default to avoid API cost.",
    )
    args = parser.parse_args()

    cfg = default_config()
    inf = Infrastructure(cfg)
    try:
        llm = LLMClient(cfg) if args.with_embeddings else None
        summary = import_benchmark_chunks(
            args.chunks,
            inf,
            llm=llm,
            with_embeddings=args.with_embeddings,
            limit=args.limit,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        inf.close()


if __name__ == "__main__":
    main()
