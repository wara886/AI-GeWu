from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "validate_web_evidence_suite.py"
SPEC = importlib.util.spec_from_file_location("validate_web_evidence_suite", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _atomic(**overrides):
    value = {
        "id": "q1",
        "question": "FastAPI Depends 的作用是什么？",
        "subject": "FastAPI Depends",
        "relation": "definition",
        "time_scope": "unspecified",
        "answer_type": "explanation",
        "reference_answer": {
            "mode": "evidence_at_runtime",
            "values": [],
            "note": "以官方文档为准。",
        },
        "evidence_policy": {
            "min_sources": 1,
            "required_authority_tier": "official_primary",
            "preferred_domains": ["fastapi.tiangolo.com"],
            "max_age_days": None,
            "cross_source_required": False,
            "citation_required": True,
        },
        "expected_behavior": "answer",
    }
    value.update(overrides)
    return value


def _case(**overrides):
    value = {
        "case_id": "web-test-001",
        "query": "联网查 FastAPI Depends 的作用并给官方来源。",
        "as_of": "2026-07-23",
        "atomic_questions": [_atomic()],
        "difficulty": "easy",
        "tags": ["official_docs"],
        "split": "candidate",
        "source": "test",
        "review_status": "proposed",
        "provenance": {
            "generator": "test",
            "model": "none",
            "batch": "test",
            "generated_at": "2026-07-23T00:00:00Z",
        },
    }
    value.update(overrides)
    return value


def test_valid_candidate_passes():
    assert MODULE.validate_case(_case(), "candidate") == []


def test_atomic_ids_must_be_contiguous():
    atomics = [_atomic(), _atomic(id="q3", question="第二个问题")]
    errors = MODULE.validate_case(_case(atomic_questions=atomics), "candidate")
    assert any("expected q2" in error for error in errors)


def test_current_fact_requires_freshness_window():
    atomic = _atomic(time_scope="current")
    errors = MODULE.validate_case(_case(atomic_questions=[atomic]), "candidate")
    assert any("current questions require max_age_days" in error for error in errors)


def test_must_abstain_requires_abstain_reference():
    atomic = _atomic(expected_behavior="must_abstain")
    errors = MODULE.validate_case(_case(atomic_questions=[atomic]), "candidate")
    assert any("must_abstain requires" in error for error in errors)


def test_cross_source_requires_two_sources():
    policy = dict(_atomic()["evidence_policy"], cross_source_required=True)
    atomic = _atomic(evidence_policy=policy)
    errors = MODULE.validate_case(_case(atomic_questions=[atomic]), "candidate")
    assert any("at least two sources" in error for error in errors)


def test_exact_policy_rule_can_answer_without_web_source():
    reference = {
        "mode": "exact",
        "values": ["不能；搜索摘要不能替代可访问正文。"],
        "note": "冻结的证据规则。",
    }
    policy = dict(_atomic()["evidence_policy"], min_sources=0, citation_required=False)
    atomic = _atomic(reference_answer=reference, evidence_policy=policy)
    assert MODULE.validate_case(_case(atomic_questions=[atomic]), "candidate") == []


def test_frozen_mode_rejects_candidate_status():
    errors = MODULE.validate_case(_case(), "frozen")
    assert any("frozen rows require" in error for error in errors)


def test_adjudicated_mode_requires_adjudicated_status():
    candidate = _case(review_status="adjudicated")
    assert MODULE.validate_case(candidate, "adjudicated") == []
