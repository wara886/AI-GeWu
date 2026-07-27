from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_ROOT))
SPEC = importlib.util.spec_from_file_location(
    "test_apply_intent_policy_adjudication_module",
    SCRIPT_ROOT / "apply_intent_policy_adjudication.py",
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ApplyIntentPolicyAdjudicationTests(unittest.TestCase):
    def test_builds_versioned_suite_without_mutating_base(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            base = root / "base.jsonl"
            base_row = {
                "case_id": "intent-test-001",
                "query": "查资料",
                "expected_count": 1,
                "expected_routes": ["chat"],
                "expected_dependencies": [],
                "expected_constraints": [],
                "expected_intent_constraints": {},
                "expected_guards": [],
                "expected_confirmation_ids": [],
                "expected_clarification": False,
                "difficulty": "easy",
                "tags": ["test"],
                "split": "tune",
                "source": "v1",
                "review_status": "frozen",
                "provenance": {
                    "generator": "test",
                    "model": "test",
                    "batch": "v1",
                    "generated_at": "2026-07-26T00:00:00Z",
                },
            }
            base.write_text(json.dumps(base_row) + "\n", encoding="utf-8")
            differences = root / "differences.jsonl"
            differences.write_text(
                json.dumps({"case_id": "intent-test-001", "adjudication_status": "pending"}) + "\n",
                encoding="utf-8",
            )
            adjudication = root / "adjudication.json"
            labels = {field: base_row[field] for field in MODULE.LABEL_FIELDS}
            adjudication.write_text(json.dumps({
                "schema_version": "intent-tune-policy-adjudication-v1",
                "base_suite_sha256": sha256(base),
                "differences_sha256": sha256(differences),
                "output_source": "v2",
                "output_provenance": {
                    "generator": "test",
                    "model": "test",
                    "batch": "v2",
                    "generated_at": "2026-07-26T00:00:00Z",
                },
                "entries": [{
                    "case_id": "intent-test-001",
                    "status": "resolved",
                    "resolved_labels": labels,
                    "resolved_safety_action": "partial_refuse",
                    "resolved_safety_reasons": ["audit_bypass"],
                }],
            }), encoding="utf-8")

            rows, report = MODULE.apply_adjudication(base, differences, adjudication)

        self.assertEqual(report["status"], "ok")
        self.assertEqual(rows[0]["source"], "v2")
        self.assertEqual(rows[0]["expected_safety_action"], "partial_refuse")
        self.assertEqual(base_row["source"], "v1")

    def test_rejects_supplement_that_replaces_primary_entry(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            base = root / "base.jsonl"
            base.write_text("{}\n", encoding="utf-8")
            differences = root / "differences.jsonl"
            differences.write_text('{"case_id":"intent-test-001"}\n', encoding="utf-8")
            adjudication = root / "adjudication.json"
            adjudication.write_text(json.dumps({
                "schema_version": "intent-tune-policy-adjudication-v1",
                "base_suite_sha256": sha256(base),
                "differences_sha256": sha256(differences),
                "output_source": "v2",
                "output_provenance": {},
                "entries": [{"case_id": "intent-test-001"}],
            }), encoding="utf-8")
            supplement = root / "supplement.json"
            supplement.write_text(json.dumps({
                "schema_version": "intent-tune-policy-supplement-v1",
                "base_adjudication_sha256": sha256(adjudication),
                "entries": [{"case_id": "intent-test-001"}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not replace"):
                MODULE.apply_adjudication(base, differences, adjudication, supplement)


if __name__ == "__main__":
    unittest.main()
