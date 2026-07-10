#!/usr/bin/env python3
"""Incrementally import curated learning documents into the product RAG store."""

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
from internal.rag.learning_import import build_learning_chunks, import_learning_chunks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--tags", default="")
    parser.add_argument("--language", default="en")
    parser.add_argument("--source-url-base", default="")
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=120)
    parser.add_argument("--with-embeddings", action="store_true")
    parser.add_argument("--with-kg", action="store_true")
    parser.add_argument("--kg-no-llm", action="store_true", help="Use deterministic KG extraction when --with-kg is set.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tags = [item.strip() for item in args.tags.split(",") if item.strip()]
    chunks = build_learning_chunks(
        args.source_dir,
        domain=args.domain,
        tags=tags,
        language=args.language,
        source_url_base=args.source_url_base,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    cfg = default_config()
    inf = Infrastructure(cfg)
    try:
        llm = LLMClient(cfg) if args.with_embeddings else None
        if args.with_kg:
            if args.kg_no_llm:
                inf.kg = KGStore(inf, cfg, None)
            else:
                kg_llm = LLMClient(cfg)
                inf.kg = KGStore(inf, cfg, lambda system, user: kg_llm.chat([kg_message(user)], system_prompt=system))
        summary = import_learning_chunks(
            chunks,
            inf,
            llm=llm,
            with_embeddings=args.with_embeddings,
            dry_run=args.dry_run,
        )
        summary.update({
            "source_dir": str(Path(args.source_dir).resolve()),
            "domain": args.domain,
            "tags": tags,
        })
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        inf.close()


def kg_message(content: str):
    from internal.llm.llm import Message

    return Message(role="user", content=content)


if __name__ == "__main__":
    main()
