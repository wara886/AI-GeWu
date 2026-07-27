from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "finalize_web_holdout_v2",
    ROOT / "scripts" / "finalize_web_holdout_v2.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _retrieval(passed=True):
    value = {"passed": 1 if passed else 0, "total": 1, "rate": 1.0 if passed else 0.0}
    return {"metrics": {name: dict(value) for name in MODULE.REQUIRED_RETRIEVAL_METRICS}, "runtime": {}}


def test_all_gates_must_pass_before_shadow():
    report = MODULE.finalize(
        {"case_count": 1, "atomic_question_count": 1},
        _retrieval(),
        {"claim_evidence_error_count": 0},
        {"candidate_count": 1},
        {"status": "ok", "errors": []},
        {"status": "ok", "errors": []},
        {"status": "pass", "freeze_allowed": True},
    )
    assert report["status"] == "pass"
    assert report["web_shadow_allowed"] is True


def test_failure_is_preserved_and_rerun_is_forbidden():
    report = MODULE.finalize(
        {"case_count": 1, "atomic_question_count": 1},
        _retrieval(passed=False),
        {"claim_evidence_error_count": 0},
        {"candidate_count": 1},
        {"status": "error", "errors": ["invalid accept"]},
        {"status": "ok", "errors": []},
        {"status": "needs_adjudication", "freeze_allowed": False},
    )
    assert report["status"] == "fail"
    assert report["web_shadow_allowed"] is False
    assert report["holdout_rerun_allowed"] is False
    assert any(item["gate"] == "review_a_validator" for item in report["failures"])
