from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


VALIDATE = _module("validate_paper_selection_reviews")
COMPARE = _module("compare_paper_selection_reviews")


def _review(**overrides):
    value = {
        "paper_id": "paper-s3-ai-agent-001",
        "reviewer_id": "reviewer-a",
        "reviewer_model": "test",
        "decision": "accept",
        "confidence": 0.8,
        "topic_relevance": "high",
        "selection_role": "frontier",
        "exclusion_reasons": [],
        "issue_codes": [],
        "rationale": "The title and abstract directly study LLM agent planning.",
        "proposed_patch": {},
    }
    value.update(overrides)
    return value


def test_valid_review_passes():
    assert VALIDATE.validate_review(_review()) == []


def test_accept_cannot_patch_candidate():
    errors = VALIDATE.validate_review(_review(proposed_patch={"track": "non-imaging-optics"}))
    assert any("cannot include" in error for error in errors)


def test_abstain_requires_insufficient_labels():
    errors = VALIDATE.validate_review(_review(decision="abstain"))
    assert any("abstain requires" in error for error in errors)


def test_abstain_can_preserve_known_topic_when_role_is_uncertain():
    review = _review(decision="abstain", selection_role="insufficient_evidence")
    assert VALIDATE.validate_review(review) == []


def test_kappa_is_one_for_identical_labels():
    assert COMPARE.cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0


def test_kappa_handles_single_constant_label():
    assert COMPARE.cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
