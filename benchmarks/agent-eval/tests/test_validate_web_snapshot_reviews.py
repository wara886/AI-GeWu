from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "validate_web_snapshot_reviews.py"
SPEC = importlib.util.spec_from_file_location("validate_web_snapshot_reviews", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _snapshot(**overrides):
    source = {
        "url": "https://example.com/a",
        "title": "Example",
        "domain": "example.com",
        "snippet": "Evidence",
    }
    value = {
        "snapshot_id": "web-snapshot-s3a-001-q1",
        "capture_status": "success",
        "expected_behavior": "answer",
        "required_min_sources": 1,
        "sources": [source],
    }
    value.update(overrides)
    return value


def _review(**overrides):
    value = {
        "snapshot_id": "web-snapshot-s3a-001-q1",
        "reviewer_id": "a",
        "reviewer_model": "test",
        "decision": "accept",
        "confidence": 0.9,
        "accepted_source_urls": ["https://example.com/a"],
        "rejected_source_urls": [],
        "evidence_labels": {"https://example.com/a": "supports"},
        "rationale": "摘要直接支持。",
        "policy_revision": {},
    }
    value.update(overrides)
    return value


def test_valid_accept_passes():
    assert MODULE.validate_review(_review(), _snapshot()) == []


def test_accept_requires_supporting_label():
    review = _review(
        accepted_source_urls=[],
        rejected_source_urls=["https://example.com/a"],
        evidence_labels={"https://example.com/a": "context_only"},
    )
    errors = MODULE.validate_review(review, _snapshot())
    assert any("supporting source count" in error for error in errors)


def test_skipped_snapshot_requires_skipped_decision():
    snapshot = _snapshot(capture_status="skipped_policy", sources=[], required_min_sources=0)
    review = _review(
        decision="skipped_policy",
        accepted_source_urls=[],
        rejected_source_urls=[],
        evidence_labels={},
    )
    assert MODULE.validate_review(review, snapshot) == []


def test_expected_gap_only_allows_partial_behavior():
    review = _review(
        decision="expected_gap",
        accepted_source_urls=[],
        rejected_source_urls=["https://example.com/a"],
        evidence_labels={"https://example.com/a": "irrelevant"},
    )
    errors = MODULE.validate_review(review, _snapshot())
    assert any("partial_or_abstain" in error for error in errors)
