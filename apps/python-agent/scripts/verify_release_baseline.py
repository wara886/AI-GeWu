#!/usr/bin/env python3
"""Verify the public release manifest and any available local benchmark assets."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict


APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parents[1]
BASELINE_PATH = APP_ROOT / "config" / "release_baseline.json"


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected object in {path}")
    return value


def _count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_close(name: str, actual: float, expected: float, tolerance: float = 0.00005) -> None:
    if not math.isclose(actual, expected, abs_tol=tolerance):
        raise AssertionError(f"{name}: expected {expected:.4f}, got {actual:.8f}")


def verify() -> Dict[str, Any]:
    baseline = _load_json(BASELINE_PATH)
    rag = baseline["rag_benchmark"]
    artifact_path = REPO_ROOT / rag["artifact"]
    data_root = REPO_ROOT / "benchmarks" / "rag-benchmark" / "data"
    data_paths = {
        "documents": data_root / "corpus" / "documents.jsonl",
        "chunks": data_root / "chunks" / "chunks.jsonl",
        "queries": data_root / "golden_queries" / "v2" / "queries.jsonl",
    }
    expected_metrics = rag["metrics"]
    if rag.get("storage") != "local-only":
        raise AssertionError("rag_benchmark.storage must be local-only")
    for name in ("ndcg@10", "recall@10", "hit_rate@10", "hit_rate@1"):
        value = float(expected_metrics[name])
        if not 0.0 <= value <= 1.0:
            raise AssertionError(f"{name}: expected a value between 0 and 1")

    local_paths = [artifact_path, *data_paths.values()]
    available = [path.exists() for path in local_paths]
    if not any(available):
        return {
            "status": "manifest-only",
            "baseline": str(BASELINE_PATH.relative_to(REPO_ROOT)),
            "artifact": rag["artifact"],
            "counts": {name: int(rag[name]) for name in data_paths},
            "metrics": {name: round(float(value), 4) for name, value in expected_metrics.items()},
            "scope": rag["scope"],
        }
    if not all(available):
        missing = [str(path.relative_to(REPO_ROOT)) for path in local_paths if not path.exists()]
        raise AssertionError("incomplete local benchmark workspace: " + ", ".join(missing))

    expected_hashes = {"artifact": rag["artifact_sha256"], **rag["data_sha256"]}
    actual_hashes = {
        "artifact": _sha256(artifact_path),
        **{name: _sha256(path) for name, path in data_paths.items()},
    }
    for name, actual in actual_hashes.items():
        if actual != expected_hashes[name]:
            raise AssertionError(f"{name} sha256 mismatch")

    artifact = _load_json(artifact_path)
    summary = artifact.get("best", {}).get("summary", {})
    if not summary:
        raise AssertionError(f"missing best.summary in {artifact_path}")

    counts = {name: _count_jsonl(path) for name, path in data_paths.items()}
    for name, actual in counts.items():
        expected = int(rag[name])
        if actual != expected:
            raise AssertionError(f"{name}: expected {expected}, got {actual}")

    for name in ("ndcg@10", "recall@10", "hit_rate@10", "hit_rate@1"):
        _assert_close(name, float(summary[name]), float(expected_metrics[name]))

    return {
        "status": "local-assets-verified",
        "baseline": str(BASELINE_PATH.relative_to(REPO_ROOT)),
        "artifact": str(artifact_path.relative_to(REPO_ROOT)),
        "counts": counts,
        "metrics": {name: round(float(summary[name]), 4) for name in expected_metrics},
        "scope": rag["scope"],
    }


def main() -> int:
    try:
        result = verify()
    except (AssertionError, KeyError, OSError, TypeError, ValueError) as exc:
        print(f"RELEASE_BASELINE_FAIL {exc}", file=sys.stderr)
        return 1
    print("RELEASE_BASELINE_OK " + json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
