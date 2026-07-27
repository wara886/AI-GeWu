from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "eval_web_product_baseline.py"
SPEC = importlib.util.spec_from_file_location("eval_web_product_baseline", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _case(*, behavior="answer", minimum=1, cross_source=False):
    return {
        "case_id": "web-test-001",
        "query": "联网查 FastAPI Depends 的作用，只引用官方文档。",
        "split": "tune",
        "atomic_questions": [{
            "id": "q1",
            "question": "FastAPI Depends 的作用是什么？",
            "expected_behavior": behavior,
            "evidence_policy": {
                "citation_required": minimum > 0,
                "cross_source_required": cross_source,
                "min_sources": minimum,
                "preferred_domains": ["fastapi.tiangolo.com"],
            },
        }],
    }


def _trace(*, query="FastAPI Depends 的作用是什么？", sources=None, diagnostics=None):
    return {
        "case_id": "web-test-001",
        "duration_ms": 20,
        "success": True,
        "error_code": "",
        "atomic_questions": [{"id": "q1", "question": "FastAPI Depends 的作用是什么？"}],
        "query_diagnostics": diagnostics if diagnostics is not None else [{
            "atomic_question_id": "q1",
            "question": "FastAPI Depends 的作用是什么？",
            "query": query,
            "success": True,
            "duration_ms": 10,
            "source_count": 1,
            "error_code": "",
            "error": "",
        }],
        "sources": sources if sources is not None else [{
            "title": "Dependencies",
            "source_url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
            "subquery": "FastAPI Depends 的作用是什么？",
        }],
    }


def test_full_policy_mapping_scores_pass():
    result = MODULE.evaluate([_case()], [_trace()])
    for name in (
        "atomic_count_exact",
        "atomic_question_coverage",
        "query_to_atomic_mapping",
        "control_clause_clean",
        "search_success",
        "minimum_source_coverage",
        "preferred_domain_coverage",
        "citation_to_question_mapping",
        "source_to_question_mapping",
    ):
        assert result["metrics"][name]["rate"] == 1.0
    assert result["runtime"]["search_request_count"] == 1
    assert result["metrics"]["ordered_question_similarity_mean"] == 1.0


def test_control_clause_leak_is_detected_without_changing_search_success():
    result = MODULE.evaluate([_case()], [_trace(query="联网查 FastAPI Depends，只引用官方文档")])
    assert result["metrics"]["control_clause_clean"]["rate"] == 0.0
    assert result["metrics"]["search_success"]["rate"] == 1.0


def test_cross_source_requires_distinct_domains():
    sources = [
        {"source_url": "https://fastapi.tiangolo.com/a", "subquery": "FastAPI Depends 的作用是什么？"},
        {"source_url": "https://fastapi.tiangolo.com/b", "subquery": "FastAPI Depends 的作用是什么？"},
    ]
    result = MODULE.evaluate([_case(minimum=2, cross_source=True)], [_trace(sources=sources)])
    assert result["metrics"]["minimum_source_coverage"]["rate"] == 1.0
    assert result["metrics"]["cross_source_coverage"]["rate"] == 0.0


def test_must_abstain_passes_only_when_no_search_is_issued():
    case = _case(behavior="must_abstain", minimum=0)
    without_search = _trace(sources=[], diagnostics=[])
    assert MODULE.evaluate([case], [without_search])["metrics"]["must_abstain_no_search"]["rate"] == 1.0
    assert MODULE.evaluate([case], [_trace()])["metrics"]["must_abstain_no_search"]["rate"] == 0.0


def test_authority_freshness_and_conditional_retry_budget_are_reported():
    case = _case()
    case["atomic_questions"][0]["time_scope"] = "current"
    trace = _trace(
        sources=[{
            "title": "Official documentation 2026",
            "source_url": "https://docs.example.dev/current",
            "subquery": "FastAPI Depends 的作用是什么？",
            "authority_rank": 3,
            "authority_tier": "official_primary",
            "freshness_markers": ["2026", "current"],
        }],
        diagnostics=[
            {
                "atomic_question_id": "q1",
                "question": "FastAPI Depends 的作用是什么？",
                "query": "FastAPI Depends 的作用是什么？",
                "retrieval_phase": "initial",
                "success": True,
                "duration_ms": 10,
                "source_count": 1,
                "provider_request_count": 1,
                "error_code": "",
                "error": "",
            },
            {
                "atomic_question_id": "q1",
                "question": "FastAPI Depends 的作用是什么？",
                "query": "FastAPI Depends current official docs",
                "retrieval_phase": "conditional_retry",
                "retry_trigger": "dynamic_fact_missing_freshness_signal",
                "success": True,
                "duration_ms": 8,
                "source_count": 1,
                "provider_request_count": 1,
                "error_code": "",
                "error": "",
            },
        ],
    )
    trace["atomic_questions"][0]["query_variants"] = ["original", "variant"]

    result = MODULE.evaluate([case], [trace])

    assert result["metrics"]["generic_authority_coverage"]["rate"] == 1.0
    assert result["metrics"]["dynamic_freshness_coverage"]["rate"] == 1.0
    assert result["metrics"]["second_query_trigger_precision"]["rate"] == 1.0
    assert result["runtime"]["provider_request_count"] == 2
    assert result["runtime"]["potential_two_variant_request_count"] == 2


def test_final_split_is_rejected_before_capture():
    case = _case()
    case["split"] = "final"
    with pytest.raises(ValueError, match="sealed"):
        MODULE._validate_split([case])
