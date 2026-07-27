from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "compare_web_answer_reviews", ROOT / "scripts" / "compare_web_answer_reviews.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _review(answer_id: str, decision: str = "accept", support: str = "supported"):
    return {
        "answer_id": answer_id,
        "decision": decision,
        "atomic_reviews": [{
            "atomic_id": "q1",
            "support_status": support,
            "supported_source_urls": ["https://example.com/a"] if support == "supported" else [],
            "unsupported_claims": [] if support == "supported" else ["证据不足"],
        }],
        "rationale": "审核理由",
    }


def _write(path: Path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def test_dual_accept_allows_freeze(tmp_path):
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    rows = [_review("answer-1"), _review("answer-2")]
    _write(left, rows)
    _write(right, rows)

    report, disagreements = MODULE.compare_reviews(left, right)

    assert report["status"] == "pass"
    assert report["freeze_allowed"] is True
    assert report["dual_accept_count"] == 2
    assert disagreements == []


def test_decision_or_atomic_difference_requires_adjudication(tmp_path):
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    _write(left, [_review("answer-1"), _review("answer-2")])
    _write(right, [_review("answer-1", "revise", "partial"), _review("answer-2")])

    report, disagreements = MODULE.compare_reviews(left, right)

    assert report["status"] == "needs_adjudication"
    assert report["freeze_allowed"] is False
    assert report["disagreement_count"] == 1
    assert disagreements[0]["answer_id"] == "answer-1"
    assert disagreements[0]["atomic_disagreements"][0]["reviewer_b_support"] == "partial"


def test_missing_answer_is_error(tmp_path):
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    _write(left, [_review("answer-1")])
    _write(right, [_review("answer-1"), _review("answer-2")])

    report, _ = MODULE.compare_reviews(left, right)

    assert report["status"] == "error"
    assert report["missing_from_a"] == ["answer-2"]


def test_different_valid_url_subsets_are_audited_without_blocking_freeze(tmp_path):
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    left_row = _review("answer-1")
    right_row = _review("answer-1")
    right_row["atomic_reviews"][0]["supported_source_urls"] = ["https://example.com/b"]
    _write(left, [left_row])
    _write(right, [right_row])

    report, disagreements = MODULE.compare_reviews(left, right)

    assert report["status"] == "pass"
    assert report["freeze_allowed"] is True
    assert report["source_url_disagreement_count"] == 1
    assert disagreements == []


def test_disagreement_packet_contains_only_review_conflicts(tmp_path):
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    candidates = tmp_path / "candidates.jsonl"
    packet = tmp_path / "packet.jsonl"
    output = tmp_path / "comparison.json"
    disagreements = tmp_path / "disagreements.jsonl"
    _write(left, [_review("answer-1"), _review("answer-2")])
    _write(right, [_review("answer-1", "revise", "partial"), _review("answer-2")])
    _write(candidates, [{"answer_id": "answer-1"}, {"answer_id": "answer-2"}])

    original_argv = sys.argv
    sys.argv = [
        "compare_web_answer_reviews.py",
        "--review-a", str(left),
        "--review-b", str(right),
        "--output", str(output),
        "--disagreements", str(disagreements),
        "--candidates", str(candidates),
        "--adjudication-packet", str(packet),
    ]
    try:
        assert MODULE.main() == 0
    finally:
        sys.argv = original_argv

    rows = [json.loads(line) for line in packet.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"answer_id": "answer-1"}]
    assert json.loads(output.read_text(encoding="utf-8"))["adjudication_packet_count"] == 1
