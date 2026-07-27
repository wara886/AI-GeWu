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


ADJUDICATE = _module("adjudicate_web_snapshot_reviews")


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _snapshot(snapshot_id: str, minimum: int = 1) -> dict:
    return {
        "snapshot_id": snapshot_id,
        "capture_status": "success",
        "required_min_sources": minimum,
        "sources": [{"url": "https://example.com/a"}, {"url": "https://example.com/b"}],
    }


def _review(snapshot_id: str, accepted: list[str], decision: str = "accept") -> dict:
    all_urls = {"https://example.com/a", "https://example.com/b"}
    return {
        "snapshot_id": snapshot_id,
        "decision": decision,
        "accepted_source_urls": accepted,
        "evidence_labels": {
            url: "supports" if url in accepted else "irrelevant" for url in all_urls
        },
    }


def test_adjudicator_requires_dual_accept_and_enough_shared_sources(tmp_path):
    snapshot_path = tmp_path / "snapshot.jsonl"
    left_path = tmp_path / "left.jsonl"
    right_path = tmp_path / "right.jsonl"
    output_path = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    ids = ["web-snapshot-test-001-q1", "web-snapshot-test-002-q1"]
    _write(snapshot_path, [_snapshot(ids[0]), _snapshot(ids[1], minimum=2)])
    _write(left_path, [
        _review(ids[0], ["https://example.com/a"]),
        _review(ids[1], ["https://example.com/a", "https://example.com/b"]),
    ])
    _write(right_path, [
        _review(ids[0], ["https://example.com/a"]),
        _review(ids[1], ["https://example.com/a"]),
    ])
    report = ADJUDICATE.adjudicate(snapshot_path, left_path, right_path, output_path, report_path)
    assert report["decision_counts"] == {"accept": 1, "retry_targeted": 1}
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["decision"] == "accept"
    assert rows[1]["decision"] == "retry_targeted"
    assert report["can_freeze_validation_or_final"] is False


def test_adjudicator_never_promotes_decision_disagreement(tmp_path):
    snapshot_path = tmp_path / "snapshot.jsonl"
    left_path = tmp_path / "left.jsonl"
    right_path = tmp_path / "right.jsonl"
    output_path = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    snapshot_id = "web-snapshot-test-001-q1"
    _write(snapshot_path, [_snapshot(snapshot_id)])
    _write(left_path, [_review(snapshot_id, ["https://example.com/a"])])
    _write(right_path, [_review(snapshot_id, [], decision="retry_targeted")])
    report = ADJUDICATE.adjudicate(snapshot_path, left_path, right_path, output_path, report_path)
    assert report["decision_counts"] == {"retry_targeted": 1}
