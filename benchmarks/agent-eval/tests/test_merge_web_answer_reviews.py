from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "merge_web_answer_reviews", ROOT / "scripts" / "merge_web_answer_reviews.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_overlays_targeted_reviews_and_preserves_order(tmp_path):
    candidates = tmp_path / "candidates.jsonl"
    base = tmp_path / "base.jsonl"
    replacement = tmp_path / "replacement.jsonl"
    output = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    _write(candidates, [
        {"answer_id": "a", "split": "tune"},
        {"answer_id": "b", "split": "tune"},
    ])
    _write(base, [
        {"answer_id": "a", "decision": "accept"},
        {"answer_id": "b", "decision": "revise"},
    ])
    _write(replacement, [{"answer_id": "b", "decision": "accept"}])

    report = MODULE.merge_reviews(base, [replacement], candidates, output, report_path)

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [(row["answer_id"], row["decision"]) for row in rows] == [
        ("a", "accept"), ("b", "accept")
    ]
    assert report["replaced_answer_ids"] == ["b"]
    assert report["order_preserved"] is True
    assert report["final_split_executed"] is False


@pytest.mark.parametrize("failure", ["unknown", "duplicate", "base_mismatch", "final"])
def test_rejects_unsafe_review_merges(tmp_path, failure):
    candidates = tmp_path / "candidates.jsonl"
    base = tmp_path / "base.jsonl"
    replacement_a = tmp_path / "replacement-a.jsonl"
    replacement_b = tmp_path / "replacement-b.jsonl"
    split = "final" if failure == "final" else "tune"
    candidate_rows = [{"answer_id": "a", "split": split}]
    if failure == "base_mismatch":
        candidate_rows.append({"answer_id": "b", "split": split})
    _write(candidates, candidate_rows)
    _write(base, [{"answer_id": "a", "decision": "accept"}])
    answer_id = "missing" if failure == "unknown" else "a"
    _write(replacement_a, [{"answer_id": answer_id, "decision": "accept"}])
    paths = [replacement_a]
    if failure == "duplicate":
        _write(replacement_b, [{"answer_id": "a", "decision": "accept"}])
        paths.append(replacement_b)

    with pytest.raises(ValueError):
        MODULE.merge_reviews(
            base, paths, candidates, tmp_path / "output.jsonl", tmp_path / "report.json"
        )
