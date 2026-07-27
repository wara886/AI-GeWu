from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


INDEX = _module("build_web_resolution_index")


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_resolution_index_prefers_latest_accepted_evidence_stage(tmp_path):
    snapshot_id = "web-snapshot-test-001-q1"
    base = {
        "snapshot_id": snapshot_id, "case_id": "web-test-001", "atomic_id": "q1",
        "captured_at": "2026-07-23T00:00:00Z", "query_sha256": "a" * 64,
        "required_min_sources": 1,
    }
    review_retry = {"snapshot_id": snapshot_id, "decision": "retry_targeted", "accepted_source_urls": []}
    review_accept = {"snapshot_id": snapshot_id, "decision": "accept", "accepted_source_urls": ["https://example.com"]}
    paths = {name: tmp_path / f"{name}.jsonl" for name in (
        "base", "initial", "semantic_snapshot", "semantic", "extract_snapshot", "extract",
    )}
    _write(paths["base"], [base])
    _write(paths["initial"], [review_retry])
    _write(paths["semantic_snapshot"], [base | {"captured_at": "2026-07-23T01:00:00Z"}])
    _write(paths["semantic"], [review_retry])
    _write(paths["extract_snapshot"], [base | {"captured_at": "2026-07-23T02:00:00Z"}])
    _write(paths["extract"], [review_accept])
    rows = INDEX.build_index(
        paths["base"], paths["initial"], paths["semantic_snapshot"],
        paths["semantic"], paths["extract_snapshot"], paths["extract"],
    )
    assert rows[0]["final_decision"] == "accept"
    assert rows[0]["evidence_stage"] == "extract_retry"
    assert rows[0]["evidence_captured_at"] == "2026-07-23T02:00:00Z"


def test_resolution_index_applies_only_accepted_targeted_override(tmp_path):
    snapshot_id = "web-snapshot-test-001-q1"
    base = {
        "snapshot_id": snapshot_id, "case_id": "web-test-001", "atomic_id": "q1",
        "captured_at": "2026-07-23T00:00:00Z", "query_sha256": "a" * 64,
        "required_min_sources": 1,
    }
    retry = {"snapshot_id": snapshot_id, "decision": "retry_targeted", "accepted_source_urls": []}
    accept = {"snapshot_id": snapshot_id, "decision": "accept", "accepted_source_urls": ["https://example.com"]}
    paths = {name: tmp_path / f"{name}.jsonl" for name in (
        "base", "initial", "semantic_snapshot", "semantic", "extract_snapshot", "extract",
        "override_snapshot", "override",
    )}
    for name in ("base", "semantic_snapshot", "extract_snapshot"):
        _write(paths[name], [base])
    for name in ("initial", "semantic", "extract"):
        _write(paths[name], [retry])
    _write(paths["override_snapshot"], [base | {"captured_at": "2026-07-23T03:00:00Z"}])
    _write(paths["override"], [accept])
    rows = INDEX.build_index(
        paths["base"], paths["initial"], paths["semantic_snapshot"], paths["semantic"],
        paths["extract_snapshot"], paths["extract"], [(paths["override_snapshot"], paths["override"])],
    )
    assert rows[0]["final_decision"] == "accept"
    assert rows[0]["evidence_stage"] == "targeted_override_retry"
