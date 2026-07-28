#!/usr/bin/env python3
"""Verify the frozen release facts against tracked benchmark artifacts."""

from __future__ import annotations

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


def _assert_close(name: str, actual: float, expected: float, tolerance: float = 0.00005) -> None:
    if not math.isclose(actual, expected, abs_tol=tolerance):
        raise AssertionError(f"{name}: expected {expected:.4f}, got {actual:.8f}")


def verify() -> Dict[str, Any]:
    baseline = _load_json(BASELINE_PATH)
    rag = baseline["rag_benchmark"]
    artifact_path = REPO_ROOT / rag["artifact"]
    artifact = _load_json(artifact_path)
    summary = artifact.get("best", {}).get("summary", {})
    if not summary:
        raise AssertionError(f"missing best.summary in {artifact_path}")

    data_root = REPO_ROOT / "benchmarks" / "rag-benchmark" / "data"
    counts = {
        "documents": _count_jsonl(data_root / "corpus" / "documents.jsonl"),
        "chunks": _count_jsonl(data_root / "chunks" / "chunks.jsonl"),
        "queries": _count_jsonl(data_root / "golden_queries" / "v2" / "queries.jsonl"),
    }
    for name, actual in counts.items():
        expected = int(rag[name])
        if actual != expected:
            raise AssertionError(f"{name}: expected {expected}, got {actual}")

    expected_metrics = rag["metrics"]
    for name in ("ndcg@10", "recall@10", "hit_rate@10", "hit_rate@1"):
        _assert_close(name, float(summary[name]), float(expected_metrics[name]))

    return {
        "status": "ok",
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
