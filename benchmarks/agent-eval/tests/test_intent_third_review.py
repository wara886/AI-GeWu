from __future__ import annotations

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


VALIDATOR = load_module(
    "test_third_review_validator", ROOT / "scripts" / "validate_intent_third_review.py"
)
INTENT_VALIDATOR = ROOT / "scripts" / "validate_intent_suite.py"


def labels():
    return {
        "expected_count": 2,
        "expected_routes": ["chat", "web"],
        "expected_dependencies": [["i1", "i2"]],
        "expected_constraints": [],
        "expected_intent_constraints": {},
        "expected_confirmation_ids": [],
        "expected_clarification": False,
    }


def payload(model="claude-sonnet-4-6"):
    return {
        "schema_version": 1,
        "reviewer": {
            "identity": "anthropic-claude-reviewer-c",
            "model": model,
            "independence_note": "No repository or prior reviews were accessed.",
        },
        "reviews": [
            {
                "case_id": case_id,
                "decision": "resolve",
                "confidence": 0.9,
                "rationale": "Independent semantic review.",
                "reviewed_labels": labels(),
            }
            for case_id in sorted(VALIDATOR.EXPECTED_IDS)
        ],
    }


class IntentThirdReviewTests(unittest.TestCase):
    def validate(self, value):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "review.json"
            path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
            return VALIDATOR.validate_third_review(path, INTENT_VALIDATOR)

    def test_accepts_complete_heterogeneous_review(self):
        report = self.validate(payload())
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["all_cases_resolved"])

    def test_rejects_same_family_reviewer(self):
        report = self.validate(payload("gpt-5"))
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("heterogeneous" in error for error in report["errors"]))

    def test_accepts_same_family_only_with_explicit_override(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "review.json"
            path.write_text(json.dumps(payload("gpt-5"), ensure_ascii=False), encoding="utf-8")
            report = VALIDATOR.validate_third_review(path, INTENT_VALIDATOR, allow_same_family=True)
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["same_family_reviewer"])
        self.assertTrue(report["same_family_override_applied"])

    def test_abstain_keeps_adjudication_open(self):
        value = payload()
        value["reviews"][0]["decision"] = "abstain"
        report = self.validate(value)
        self.assertEqual(report["status"], "ok")
        self.assertFalse(report["all_cases_resolved"])


if __name__ == "__main__":
    unittest.main()
