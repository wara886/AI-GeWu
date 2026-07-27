from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "finalize_web_answer_tune_reviews", ROOT / "scripts" / "finalize_web_answer_tune_reviews.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _files(tmp_path: Path, adjudication_decision: str = "revise"):
    candidates = tmp_path / "candidates.jsonl"
    comparison = tmp_path / "comparison.json"
    adjudication = tmp_path / "adjudication.jsonl"
    _write_jsonl(candidates, [{"answer_id": "a1"}, {"answer_id": "a2"}])
    comparison.write_text(json.dumps({"dual_accept_answer_ids": ["a1"]}), encoding="utf-8")
    _write_jsonl(adjudication, [{
        "answer_id": "a2",
        "decision": adjudication_decision,
        "atomic_reviews": [{"atomic_id": "q1"}],
        "rationale": "第三方结论",
    }])
    return candidates, comparison, adjudication


def test_finalizer_keeps_any_adjudicated_revision_out_of_freeze(tmp_path):
    candidates, comparison, adjudication = _files(tmp_path, "revise")

    resolved, report = MODULE.finalize(candidates, comparison, adjudication)

    assert report["status"] == "needs_revision"
    assert report["freeze_allowed"] is False
    assert report["revision_answer_ids"] == ["a2"]
    assert resolved[0]["resolution_source"] == "strict_dual_accept"


def test_finalizer_allows_freeze_only_after_all_resolve_accept(tmp_path):
    candidates, comparison, adjudication = _files(tmp_path, "accept")

    _resolved, report = MODULE.finalize(candidates, comparison, adjudication)

    assert report["status"] == "pass"
    assert report["freeze_allowed"] is True


def test_finalizer_rejects_incomplete_adjudication(tmp_path):
    candidates, comparison, adjudication = _files(tmp_path, "accept")
    adjudication.write_text("", encoding="utf-8")

    try:
        MODULE.finalize(candidates, comparison, adjudication)
    except ValueError as exc:
        assert "coverage mismatch" in str(exc)
    else:
        raise AssertionError("incomplete adjudication must be rejected")
