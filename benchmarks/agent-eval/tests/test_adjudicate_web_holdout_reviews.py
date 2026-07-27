from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "adjudicate_web_holdout_reviews",
    ROOT / "scripts" / "adjudicate_web_holdout_reviews.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _review(case_id: str, decision: str, paths=None):
    return {
        "case_id": case_id,
        "decision": decision,
        "proposed_patch": {"paths": paths} if paths else {},
    }


def test_packet_only_contains_cases_that_need_third_review():
    cases = [
        {"case_id": "web-test-001", "query": "a"},
        {"case_id": "web-test-002", "query": "b"},
    ]
    left = [_review("web-test-001", "accept"), _review("web-test-002", "revise", {"/query": "b1"})]
    right = [_review("web-test-001", "accept"), _review("web-test-002", "revise", {"/query": "b2"})]
    packet = MODULE.build_packet(cases, left, right)
    assert [row["case_id"] for row in packet] == ["web-test-002"]
    assert packet[0]["patch_analysis"]["conflicting_paths"] == ["/query"]


def test_finalize_applies_only_reviewer_c_patch_and_excludes_abstain():
    cases = [
        {"case_id": "web-test-001", "query": "a", "review_status": "proposed"},
        {"case_id": "web-test-002", "query": "b", "review_status": "proposed"},
    ]
    left = [_review("web-test-001", "accept"), _review("web-test-002", "revise", {"/query": "left"})]
    right = [_review("web-test-001", "revise", {"/query": "right"}), _review("web-test-002", "abstain")]
    third = [_review("web-test-001", "revise", {"/query": "final"}), _review("web-test-002", "abstain")]
    accepted, resolutions = MODULE.finalize(cases, left, right, third)
    assert [(row["case_id"], row["query"]) for row in accepted] == [("web-test-001", "final")]
    assert resolutions[0]["final_decision"] == "revised"
    assert resolutions[1]["eligible_for_freeze"] is False


def test_protected_pointer_is_rejected():
    try:
        MODULE._set_pointer({"case_id": "web-test-001"}, "/case_id", "changed")
    except ValueError as exc:
        assert "unsafe" in str(exc)
    else:
        raise AssertionError("protected pointer should fail")
