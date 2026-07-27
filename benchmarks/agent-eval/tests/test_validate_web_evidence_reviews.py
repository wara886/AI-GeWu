from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "validate_web_evidence_reviews.py"
SPEC = importlib.util.spec_from_file_location("validate_web_evidence_reviews", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _review(**overrides):
    value = {
        "case_id": "web-s3a-001",
        "reviewer_id": "reviewer-a",
        "reviewer_model": "test",
        "decision": "accept",
        "confidence": 0.9,
        "issue_codes": [],
        "rationale": "标注清晰。",
        "proposed_patch": {},
    }
    value.update(overrides)
    return value


def test_accept_review_is_valid():
    assert MODULE.validate_review(_review()) == []


def test_accept_cannot_carry_patch():
    errors = MODULE.validate_review(_review(proposed_patch={"x": "y"}))
    assert any("accept reviews" in error for error in errors)


def test_revise_requires_issue_and_patch():
    errors = MODULE.validate_review(_review(decision="revise"))
    assert any("revise reviews" in error for error in errors)


def test_valid_revise_passes():
    review = _review(
        decision="revise",
        issue_codes=["subject_scope"],
        proposed_patch={"atomic_questions.q1.subject": "Temporal Server"},
    )
    assert MODULE.validate_review(review) == []
