from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "merge_web_answer_candidates", ROOT / "scripts" / "merge_web_answer_candidates.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _candidate(case_id: str, answer: str, *, split: str = "tune") -> dict:
    return {
        "answer_id": f"web-answer-{case_id}",
        "case_id": case_id,
        "split": split,
        "query": f"query-{case_id}",
        "as_of": "2026-07-24",
        "atomic_questions": [{"id": "q1", "question": "question"}],
        "answer": answer,
        "prompt_version": "v1",
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_replaces_selected_cases_and_preserves_base_order(tmp_path):
    base = tmp_path / "base.jsonl"
    replacement = tmp_path / "replacement.jsonl"
    output = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    _write(base, [_candidate("a", "old-a"), _candidate("b", "old-b")])
    patched = _candidate("b", "new-b")
    patched["prompt_version"] = "v2"
    _write(replacement, [patched])

    report = MODULE.merge_candidates(
        base, [replacement], output, report_path, expected_split="tune"
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [(row["case_id"], row["answer"]) for row in rows] == [
        ("a", "old-a"),
        ("b", "new-b"),
    ]
    assert report["replaced_case_ids"] == ["b"]
    assert report["prompt_version_counts"] == {"v1": 1, "v2": 1}
    assert report["order_preserved"] is True
    assert report["freeze_allowed"] is False
    assert report["final_split_executed"] is False


@pytest.mark.parametrize("failure", ["unknown", "identity", "duplicate", "final"])
def test_rejects_unsafe_replacement_inputs(tmp_path, failure):
    split = "final" if failure == "final" else "tune"
    base = tmp_path / "base.jsonl"
    replacement_a = tmp_path / "replacement-a.jsonl"
    replacement_b = tmp_path / "replacement-b.jsonl"
    _write(base, [_candidate("a", "old", split=split)])
    case_id = "missing" if failure == "unknown" else "a"
    patched = _candidate(case_id, "new", split=split)
    if failure == "identity":
        patched["query"] = "different query"
    _write(replacement_a, [patched])
    replacement_paths = [replacement_a]
    if failure == "duplicate":
        _write(replacement_b, [patched])
        replacement_paths.append(replacement_b)

    with pytest.raises(ValueError):
        MODULE.merge_candidates(
            base,
            replacement_paths,
            tmp_path / "output.jsonl",
            tmp_path / "report.json",
        )
