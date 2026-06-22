#!/usr/bin/env python3
"""Validate and write the immutable v1 benchmark release manifest."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_artifacts import utc_now
from benchmark_artifacts import assert_artifact_current
from benchmark_data import DataValidationError, file_sha256
from corpus.pipeline import validate_release


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing-queries", action="store_true")
    parser.add_argument("--release", default="v1")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    if args.allow_missing_queries and args.release == "v1":
        args.release = "v1-draft"
    validation = validate_release(
        root, require_queries=not args.allow_missing_queries
    )
    chunks_path = root / "data/chunks/chunks.jsonl"
    for pattern in ("*.pkl", "*.faiss"):
        for artifact in (root / "data/indexes").glob(pattern):
            assert_artifact_current(artifact, chunks_path)
    inputs = {}
    for relative in (
        "data/sources.yaml",
        "data/sources.lock.yaml",
        "config/settings.yaml",
        "data/corpus/documents.jsonl",
        "data/chunks/chunks.jsonl",
        "data/golden_queries/queries.jsonl",
    ):
        path = root / relative
        if path.exists():
            inputs[relative] = file_sha256(path)

    artifacts = {}
    for base in (root / "data/indexes", root / "results"):
        if not base.exists():
            continue
        for path in sorted(base.glob("*")):
            if path.is_file():
                artifacts[path.relative_to(root).as_posix()] = file_sha256(path)

    manifest = {
        "schema_version": 1,
        "release": args.release,
        "created_at": utc_now(),
        "pipeline_commit": _git_commit(root),
        "validation": validation,
        "inputs": inputs,
        "artifacts": artifacts,
    }
    output = root / f"data/releases/{args.release}/manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (DataValidationError, ValueError) as exc:
        raise SystemExit(str(exc))
