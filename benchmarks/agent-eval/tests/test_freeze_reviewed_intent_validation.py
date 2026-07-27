import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "benchmarks" / "agent-eval" / "scripts"


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


freeze = _load_script("freeze_reviewed_intent_validation")


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _candidate():
    return {
        "case_id": "intent-v2val-001",
        "query": "根据已上传的部署手册总结回滚步骤。",
        "expected_count": 1,
        "expected_routes": ["rag"],
        "expected_dependencies": [],
        "expected_constraints": [],
        "expected_intent_constraints": {"i1": []},
        "expected_guards": [],
        "expected_confirmation_ids": [],
        "expected_clarification": False,
        "difficulty": "easy",
        "tags": ["single"],
        "split": "candidate",
        "source": "test-candidate",
        "review_status": "proposed",
        "provenance": {
            "generator": "test",
            "model": "none",
            "batch": "test",
            "generated_at": "2026-07-27T00:00:00Z",
        },
    }


def _review(candidate_path: Path, decision: str = "accept"):
    candidate = _candidate()
    labels = {
        key: candidate[key]
        for key in (
            "expected_count",
            "expected_routes",
            "expected_dependencies",
            "expected_constraints",
            "expected_intent_constraints",
            "expected_confirmation_ids",
            "expected_clarification",
        )
    }
    return {
        "review_schema_version": 1,
        "case_id": candidate["case_id"],
        "candidate_sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        "reviewer": {
            "lane": "B",
            "identity": "test-reviewer",
            "model": "none",
            "independence_note": "isolated test",
        },
        "reviewed_at": "2026-07-27T00:01:00Z",
        "decision": decision,
        "confidence": 1.0,
        "issues": [] if decision == "accept" else [{
            "field": "labels",
            "code": "unresolved",
            "rationale": "cannot freeze",
        }],
        "reviewed_labels": labels,
    }


def test_freeze_validation_merges_a_valid_review(tmp_path):
    candidate_path = tmp_path / "candidate.jsonl"
    review_path = tmp_path / "review.jsonl"
    _write_jsonl(candidate_path, [_candidate()])
    _write_jsonl(review_path, [_review(candidate_path)])

    rows, manifest = freeze.freeze_validation(
        candidate_path,
        review_path,
        expected_lane="B",
        suite="intent-v2-validation-test",
        review_validator_path=SCRIPTS / "validate_intent_reviews.py",
        intent_validator_path=SCRIPTS / "validate_intent_suite.py",
    )

    assert rows[0]["split"] == "validation"
    assert rows[0]["review_status"] == "frozen"
    assert manifest["validation_run_count"] == 0
    assert manifest["one_shot_validation_pending"] is True


def test_freeze_validation_rejects_unresolved_review(tmp_path):
    candidate_path = tmp_path / "candidate.jsonl"
    review_path = tmp_path / "review.jsonl"
    _write_jsonl(candidate_path, [_candidate()])
    _write_jsonl(review_path, [_review(candidate_path, decision="abstain")])

    with pytest.raises(ValueError, match="unresolved review decisions"):
        freeze.freeze_validation(
            candidate_path,
            review_path,
            expected_lane="B",
            suite="intent-v2-validation-test",
            review_validator_path=SCRIPTS / "validate_intent_reviews.py",
            intent_validator_path=SCRIPTS / "validate_intent_suite.py",
        )
