#!/usr/bin/env python3
"""Evaluate deterministic Web source snapshot identity boundaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "apps" / "python-agent"
sys.path.insert(0, str(APP_ROOT))

from internal.tools.web_source_acquisition import WebSourceSnapshotCache  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError(f"line {line_number}: case must be an object")
        case_id = str(value.get("case_id") or "")
        if not case_id or case_id in seen:
            raise ValueError(f"line {line_number}: duplicate or empty case_id")
        if str(value.get("split") or "") != "regression":
            raise ValueError(f"line {line_number}: only regression split is allowed")
        if not all(isinstance(value.get(name), dict) for name in ("store", "lookup", "expected")):
            raise ValueError(f"line {line_number}: store, lookup and expected are required")
        seen.add(case_id)
        cases.append(value)
    if not cases:
        raise ValueError("identity regression dataset is empty")
    return cases


def _fixture_response(case_id: str) -> dict[str, Any]:
    return {
        "answer": "generated answer must never enter the snapshot",
        "results": [{
            "title": f"Fixture source for {case_id}",
            "url": f"https://docs.example.test/{case_id}",
            "content": "Inspectable provider candidate.",
            "score": 0.9,
        }],
    }


def _mutate_snapshot(root: Path, mutation: str) -> None:
    if not mutation:
        return
    snapshots = list(root.rglob("*.json"))
    if len(snapshots) != 1:
        raise RuntimeError(f"expected one snapshot before mutation, found {len(snapshots)}")
    path = snapshots[0]
    value = json.loads(path.read_text(encoding="utf-8"))
    if mutation == "tamper_response":
        value["response"]["results"][0]["content"] = "tampered"
    else:
        raise ValueError(f"unsupported mutation: {mutation}")
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _cache_call_args(value: dict[str, Any]) -> tuple[str, str, dict[str, Any], str, float]:
    return (
        str(value.get("provider") or ""),
        str(value.get("endpoint") or ""),
        dict(value.get("payload") or {}),
        str(value.get("request_identity") or ""),
        float(value.get("now") or 0),
    )


def evaluate_cases(cases: list[dict[str, Any]], root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    categories = Counter()
    for case in cases:
        case_id = str(case["case_id"])
        category = str(case.get("category") or "unspecified")
        categories[category] += 1
        case_root = root / case_id
        cache = WebSourceSnapshotCache(case_root, dynamic_ttl_s=30, static_ttl_s=300)
        store_provider, store_endpoint, store_payload, store_identity, store_now = _cache_call_args(case["store"])
        lookup_provider, lookup_endpoint, lookup_payload, lookup_identity, lookup_now = _cache_call_args(case["lookup"])
        stored = cache.store(
            store_provider,
            store_endpoint,
            store_payload,
            _fixture_response(case_id),
            dynamic=bool(case["store"].get("dynamic")),
            request_identity=store_identity,
            now=store_now,
        )
        _mutate_snapshot(case_root, str(case.get("mutation") or ""))
        replay = cache.lookup(
            lookup_provider,
            lookup_endpoint,
            lookup_payload,
            request_identity=lookup_identity,
            now=lookup_now,
        )
        observed = {
            "cache_hit": replay.response is not None,
            "request_changed": bool(replay.provenance.get("source_replay_request_changed")),
            "cache_key_match": (
                str(stored.get("source_cache_key") or "")
                == str(replay.provenance.get("source_cache_key") or "")
            ),
            "reason": str(replay.provenance.get("source_cache_reason") or ""),
        }
        expected = {
            "cache_hit": bool(case["expected"].get("cache_hit")),
            "request_changed": bool(case["expected"].get("request_changed")),
            "cache_key_match": bool(case["expected"].get("cache_key_match")),
            "reason": str(case["expected"].get("reason") or ""),
        }
        passed = observed == expected
        row = {
            "case_id": case_id,
            "category": category,
            "passed": passed,
            "expected": expected,
            "observed": observed,
        }
        rows.append(row)
        if not passed:
            failures.append(row)
    return {
        "status": "pass" if not failures else "fail",
        "split": "regression",
        "case_count": len(rows),
        "passed": sum(bool(row["passed"]) for row in rows),
        "failed": len(failures),
        "category_counts": dict(sorted(categories.items())),
        "cases": rows,
        "failures": failures,
        "network_requests": 0,
        "final_split_executed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Web source identity regression cases.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cases = load_cases(args.dataset)
    with tempfile.TemporaryDirectory(prefix="web-source-identity-") as temporary:
        result = evaluate_cases(cases, Path(temporary))
    result.update({
        "dataset": str(args.dataset),
        "dataset_sha256": _sha256(args.dataset),
        "evaluator_sha256": _sha256(Path(__file__)),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
