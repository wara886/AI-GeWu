#!/usr/bin/env python3
"""Step 1: collect a commit-locked official/open-source documentation corpus."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corpus.pipeline import build_official_corpus


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-lock", action="store_true")
    parser.add_argument("--registry", default="data/sources.yaml")
    parser.add_argument("--lock", default="data/sources.lock.yaml")
    parser.add_argument("--output", default="data/corpus/documents.jsonl")
    parser.add_argument("--cache", default=".cache/sources")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    print("=" * 60)
    print("Step 1: Collect Official Documentation")
    print("=" * 60)
    stats = build_official_corpus(
        project_root / args.registry,
        project_root / args.lock,
        project_root / args.output,
        project_root / args.cache,
        refresh_lock=args.refresh_lock,
    )
    stats_path = project_root / "data/corpus/stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if stats["documents"] < 300:
        raise SystemExit("Formal corpus has fewer than 300 documents.")


if __name__ == "__main__":
    main()
