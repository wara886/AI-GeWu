from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "validate_paper_selection_suite.py"
SPEC = importlib.util.spec_from_file_location("validate_paper_selection_suite", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _case(**overrides):
    value = {
        "paper_id": "paper-s3-optics-001",
        "track": "non-imaging-optics",
        "title": "A compound parabolic concentrator study",
        "authors": ["A. Author"],
        "published": "2025-01-01",
        "venue": "Applied Optics",
        "publication_type": "journal",
        "identifiers": {"doi": "10.1000/test", "arxiv_id": "", "provider_id": "crossref:test"},
        "urls": {"landing": "https://doi.org/10.1000/test", "pdf": ""},
        "abstract": "A non-imaging optical concentrator study.",
        "discovery": {
            "provider": "Crossref", "query": "nonimaging optics",
            "retrieved_at": "2026-07-23T00:00:00Z", "citation_count": 1,
            "is_open_access": "unknown", "license": "",
        },
        "evidence": {
            "metadata_urls": ["https://api.crossref.org/works/10.1000/test"],
            "retraction_checked": False, "peer_review_checked": False, "oa_checked": False,
        },
        "gold": {
            "label": "pending", "topic_relevance": "pending", "selection_role": "pending",
            "exclusion_reasons": [], "note": "",
        },
        "split": "candidate",
        "review_status": "proposed",
        "provenance": {
            "generator": "test", "model": "none", "batch": "test",
            "generated_at": "2026-07-23T00:00:00Z",
        },
    }
    value.update(overrides)
    return value


def test_valid_candidate_passes():
    assert MODULE.validate_case(_case(), "candidate") == []


def test_candidate_cannot_contain_gold_label():
    gold = dict(_case()["gold"], label="eligible", topic_relevance="high", selection_role="formal")
    errors = MODULE.validate_case(_case(gold=gold), "candidate")
    assert any("must remain pending" in error for error in errors)


def test_pdf_url_must_use_https_when_present():
    errors = MODULE.validate_case(_case(urls={"landing": "https://example.com", "pdf": "http://example.com/a.pdf"}), "candidate")
    assert any("PDF URL must use HTTPS" in error for error in errors)


def test_unknown_oa_is_allowed_without_false_negative():
    assert MODULE.validate_case(_case(), "candidate") == []


def test_frozen_requires_non_pending_gold():
    candidate = _case(split="validation", review_status="frozen")
    errors = MODULE.validate_case(candidate, "frozen")
    assert any("cannot be pending" in error for error in errors)


def test_adjudicated_case_passes_with_resolved_gold():
    gold = {
        "label": "ineligible", "topic_relevance": "out_of_scope", "selection_role": "neither",
        "exclusion_reasons": ["off_topic"], "note": "Not a non-imaging optics paper.",
    }
    candidate = _case(gold=gold, review_status="adjudicated")
    assert MODULE.validate_case(candidate, "adjudicated") == []


def test_adjudicated_case_preserves_insufficient_evidence():
    gold = {
        "label": "insufficient_evidence", "topic_relevance": "high",
        "selection_role": "insufficient_evidence",
        "exclusion_reasons": ["insufficient_metadata"], "note": "Role evidence is incomplete.",
    }
    candidate = _case(gold=gold, review_status="adjudicated")
    assert MODULE.validate_case(candidate, "adjudicated") == []
