#!/usr/bin/env python3
"""Validate and write immutable benchmark release manifests."""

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
from benchmark_policy import get_policy, resolve_project_path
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


def collect_release_artifacts(root: Path, results_dir: Path) -> dict[str, str]:
    artifacts = {}
    for path in sorted((root / "data/indexes").glob("*")):
        if path.is_file():
            artifacts[path.relative_to(root).as_posix()] = file_sha256(path)
    if results_dir.exists():
        for path in sorted(results_dir.glob("*")):
            if path.is_file():
                artifacts[path.relative_to(root).as_posix()] = file_sha256(path)
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing-queries", action="store_true")
    parser.add_argument("--benchmark-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--queries")
    parser.add_argument("--release")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    policy = get_policy(args.benchmark_version)
    release = args.release or policy.version
    if args.allow_missing_queries and release == policy.version:
        release = f"{policy.version}-draft"
    queries_path = resolve_project_path(root, args.queries or policy.default_queries)
    validation = validate_release(
        root,
        require_queries=not args.allow_missing_queries,
        benchmark_version=policy.version,
        queries_path=queries_path,
    )
    chunks_path = root / "data/chunks/chunks.jsonl"
    for pattern in ("*.pkl", "*.faiss"):
        for artifact in (root / "data/indexes").glob(pattern):
            assert_artifact_current(artifact, chunks_path)
    inputs = {}
    try:
        query_input = queries_path.relative_to(root).as_posix()
    except ValueError:
        query_input = queries_path.as_posix()
    for relative in (
        "data/sources.yaml",
        "data/sources.lock.yaml",
        "config/settings.yaml",
        "data/corpus/documents.jsonl",
        "data/chunks/chunks.jsonl",
        query_input,
    ):
        path = Path(relative)
        if not path.is_absolute():
            path = root / path
        if path.exists():
            inputs[relative] = file_sha256(path)

    artifacts = collect_release_artifacts(
        root,
        resolve_project_path(root, policy.default_results_dir),
    )

    manifest = {
        "schema_version": 1,
        "release": release,
        "benchmark_version": policy.version,
        "created_at": utc_now(),
        "pipeline_commit": _git_commit(root),
        "validation": validation,
        "inputs": inputs,
        "artifacts": artifacts,
    }
    output = root / f"data/releases/{release}/manifest.json"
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
