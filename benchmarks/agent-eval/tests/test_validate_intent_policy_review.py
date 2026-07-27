from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "validate_intent_policy_review.py"
SPEC = importlib.util.spec_from_file_location("test_validate_intent_policy_review_module", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ValidateIntentPolicyReviewTests(unittest.TestCase):
    def _write_fixture(self, root: Path, *, omit_last: bool = False):
        ids = sorted(MODULE.EXPECTED_IDS)
        suite = []
        reviews = []
        for case_id in ids:
            labels = {
                "expected_count": 1,
                "expected_routes": ["chat"],
                "expected_dependencies": [],
                "expected_constraints": [],
                "expected_intent_constraints": {},
                "expected_guards": [],
                "expected_confirmation_ids": [],
                "expected_clarification": False,
            }
            suite.append({
                "case_id": case_id,
                "query": f"query {case_id}",
                "difficulty": "easy",
                "tags": ["test"],
                **labels,
            })
            reviews.append({
                "case_id": case_id,
                "decision": "resolve",
                "confidence": 0.9,
                "rationale": "test rationale",
                "policy_note": "",
                "reviewed_labels": labels,
            })
        if omit_last:
            reviews.pop()
        suite_path = root / "suite.jsonl"
        suite_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in suite),
            encoding="utf-8",
        )
        review_path = root / "review.json"
        review_path.write_text(json.dumps({
            "schema_version": 1,
            "reviewer": {
                "identity": "isolated-reviewer",
                "model": "test-model",
                "independence_note": "isolated",
            },
            "reviews": reviews,
        }, ensure_ascii=False), encoding="utf-8")
        return review_path, suite_path

    def test_accepts_complete_review_without_writing_gold(self):
        with tempfile.TemporaryDirectory() as raw:
            review, suite = self._write_fixture(Path(raw))
            report, differences = MODULE.validate_policy_review(
                review,
                suite,
                ROOT / "scripts" / "validate_intent_suite.py",
            )

        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["review_count"], 19)
        self.assertFalse(report["gold_write_allowed"])
        self.assertEqual(differences, [])

    def test_rejects_missing_case(self):
        with tempfile.TemporaryDirectory() as raw:
            review, suite = self._write_fixture(Path(raw), omit_last=True)
            report, _ = MODULE.validate_policy_review(
                review,
                suite,
                ROOT / "scripts" / "validate_intent_suite.py",
            )

        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("missing cases" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
