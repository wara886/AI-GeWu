from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


REVIEW_VALIDATOR = load_module("test_review_validator", ROOT / "scripts" / "validate_intent_reviews.py")
COMPARATOR = load_module("test_review_comparator", ROOT / "scripts" / "compare_intent_reviews.py")
INTENT_VALIDATOR = ROOT / "scripts" / "validate_intent_suite.py"
REVIEW_VALIDATOR_PATH = ROOT / "scripts" / "validate_intent_reviews.py"


def candidate(case_id: str, query: str):
    return {
        "case_id": case_id,
        "query": query,
        "expected_count": 1,
        "expected_routes": ["chat"],
        "expected_dependencies": [],
        "expected_constraints": [],
        "expected_confirmation_ids": [],
        "expected_clarification": False,
        "difficulty": "easy",
        "tags": ["test"],
        "split": "candidate",
        "source": "test",
        "review_status": "proposed",
        "provenance": {
            "generator": "test",
            "model": "test-generator",
            "batch": "test",
            "generated_at": "2026-07-23T00:00:00Z",
        },
    }


def labels(row):
    return {
        "expected_count": row["expected_count"],
        "expected_routes": row["expected_routes"],
        "expected_dependencies": row["expected_dependencies"],
        "expected_constraints": row["expected_constraints"],
        "expected_intent_constraints": {},
        "expected_confirmation_ids": row["expected_confirmation_ids"],
        "expected_clarification": row["expected_clarification"],
    }


def review(case, candidate_hash, lane="A", decision="accept", reviewed_labels=None, issues=None):
    return {
        "review_schema_version": 1,
        "case_id": case["case_id"],
        "candidate_sha256": candidate_hash,
        "reviewer": {
            "lane": lane,
            "identity": f"reviewer-{lane}",
            "model": f"model-{lane}",
            "independence_note": "isolated test review",
        },
        "reviewed_at": "2026-07-23T00:00:00Z",
        "decision": decision,
        "confidence": 0.9,
        "issues": issues or [],
        "reviewed_labels": reviewed_labels or labels(case),
    }


class IntentReviewTests(unittest.TestCase):
    def write_jsonl(self, path: Path, rows):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def test_valid_complete_review(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            cases = [candidate("intent-test-001", "解释 BM25")]
            candidate_path = root / "candidate.jsonl"
            review_path = root / "review.jsonl"
            self.write_jsonl(candidate_path, cases)
            candidate_hash = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
            self.write_jsonl(review_path, [review(cases[0], candidate_hash)])
            report = REVIEW_VALIDATOR.validate_reviews(
                candidate_path, review_path, "A", INTENT_VALIDATOR
            )
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["review_count"], 1)

    def test_rejects_accept_with_changed_labels(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            cases = [candidate("intent-test-001", "解释 BM25")]
            candidate_path = root / "candidate.jsonl"
            review_path = root / "review.jsonl"
            self.write_jsonl(candidate_path, cases)
            candidate_hash = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
            changed = labels(cases[0])
            changed["expected_routes"] = ["web"]
            self.write_jsonl(review_path, [review(cases[0], candidate_hash, reviewed_labels=changed)])
            report = REVIEW_VALIDATOR.validate_reviews(
                candidate_path, review_path, "A", INTENT_VALIDATOR
            )
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("accepted labels differ" in item for item in report["errors"]))

    def test_comparison_emits_disagreement(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            cases = [
                candidate("intent-test-001", "解释 BM25"),
                candidate("intent-test-002", "解释 RRF"),
            ]
            candidate_path = root / "candidate.jsonl"
            review_a_path = root / "a.jsonl"
            review_b_path = root / "b.jsonl"
            self.write_jsonl(candidate_path, cases)
            candidate_hash = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
            self.write_jsonl(review_a_path, [review(row, candidate_hash, lane="A") for row in cases])
            changed = labels(cases[1])
            changed["expected_routes"] = ["web"]
            issue = [{"field": "expected_routes", "code": "route", "rationale": "requires web"}]
            self.write_jsonl(
                review_b_path,
                [
                    review(cases[0], candidate_hash, lane="B"),
                    review(
                        cases[1],
                        candidate_hash,
                        lane="B",
                        decision="revise",
                        reviewed_labels=changed,
                        issues=issue,
                    ),
                ],
            )
            report, disagreements = COMPARATOR.compare_reviews(
                candidate_path,
                review_a_path,
                review_b_path,
                REVIEW_VALIDATOR_PATH,
                INTENT_VALIDATOR,
            )
        self.assertEqual(report["status"], "needs_adjudication")
        self.assertEqual(report["disagreement_count"], 1)
        self.assertEqual(disagreements[0]["case_id"], "intent-test-002")


if __name__ == "__main__":
    unittest.main()
