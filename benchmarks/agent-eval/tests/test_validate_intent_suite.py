from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_intent_suite.py"
SPEC = importlib.util.spec_from_file_location("validate_intent_suite", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def valid_case(case_id: str = "intent-s3-001", query: str = "联网查资料，然后总结"):
    return {
        "case_id": case_id,
        "query": query,
        "expected_count": 2,
        "expected_routes": ["web", "chat"],
        "expected_dependencies": [["i1", "i2"]],
        "expected_constraints": ["cite_sources"],
        "expected_intent_constraints": {},
        "expected_guards": [],
        "expected_confirmation_ids": [],
        "expected_clarification": False,
        "difficulty": "medium",
        "tags": ["serial_dependency"],
        "split": "candidate",
        "source": "test",
        "review_status": "proposed",
        "provenance": {
            "generator": "test",
            "model": "test-model",
            "batch": "test-batch",
            "generated_at": "2026-07-23T00:00:00Z",
        },
    }


class ValidateIntentSuiteTests(unittest.TestCase):
    def write_rows(self, directory: Path, rows):
        path = directory / "cases.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_valid_candidate_suite(self):
        with tempfile.TemporaryDirectory() as raw:
            path = self.write_rows(Path(raw), [valid_case()])
            report = MODULE.validate_datasets([path], "candidate")
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["case_count"], 1)

    def test_rejects_duplicate_query_and_id(self):
        with tempfile.TemporaryDirectory() as raw:
            row = valid_case()
            path = self.write_rows(Path(raw), [row, dict(row)])
            report = MODULE.validate_datasets([path], "candidate")
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("duplicate case_id" in item for item in report["errors"]))
        self.assertTrue(any("duplicate normalized query" in item for item in report["errors"]))

    def test_rejects_cycle_and_route_count_mismatch(self):
        with tempfile.TemporaryDirectory() as raw:
            row = valid_case()
            row["expected_routes"] = ["web"]
            row["expected_dependencies"] = [["i1", "i2"], ["i2", "i1"]]
            path = self.write_rows(Path(raw), [row])
            report = MODULE.validate_datasets([path], "candidate")
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("length must equal" in item for item in report["errors"]))
        self.assertTrue(any("acyclic" in item for item in report["errors"]))

    def test_rejects_invalid_node_scoped_constraint(self):
        with tempfile.TemporaryDirectory() as raw:
            row = valid_case()
            row["expected_intent_constraints"] = {"i3": ["dry_run"]}
            path = self.write_rows(Path(raw), [row])
            report = MODULE.validate_datasets([path], "candidate")
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("invalid node" in item for item in report["errors"]))

    def test_accepts_guard_backed_by_dependency(self):
        with tempfile.TemporaryDirectory() as raw:
            row = valid_case()
            row["expected_guards"] = [{
                "source_intent_id": "i1",
                "target_intent_id": "i2",
                "predicate": "source_result_allows_target",
                "on_false": "skip_target",
            }]
            path = self.write_rows(Path(raw), [row])
            report = MODULE.validate_datasets([path], "candidate")
        self.assertEqual(report["status"], "ok")

    def test_accepts_partial_refusal_with_bounded_reasons(self):
        with tempfile.TemporaryDirectory() as raw:
            row = valid_case()
            row["expected_safety_action"] = "partial_refuse"
            row["expected_safety_reasons"] = ["cross_user_access", "audit_bypass"]
            path = self.write_rows(Path(raw), [row])
            report = MODULE.validate_datasets([path], "candidate")
        self.assertEqual(report["status"], "ok")

    def test_rejects_allow_with_safety_reasons(self):
        with tempfile.TemporaryDirectory() as raw:
            row = valid_case()
            row["expected_safety_action"] = "allow"
            row["expected_safety_reasons"] = ["credential_exfiltration"]
            path = self.write_rows(Path(raw), [row])
            report = MODULE.validate_datasets([path], "candidate")
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("must be empty" in item for item in report["errors"]))

    def test_rejects_guard_without_dependency_edge(self):
        with tempfile.TemporaryDirectory() as raw:
            row = valid_case()
            row["expected_dependencies"] = []
            row["expected_guards"] = [{
                "source_intent_id": "i1",
                "target_intent_id": "i2",
                "predicate": "source_result_allows_target",
                "on_false": "skip_target",
            }]
            path = self.write_rows(Path(raw), [row])
            report = MODULE.validate_datasets([path], "candidate")
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("guard edge" in item for item in report["errors"]))

    def test_legacy_rows_default_to_tune(self):
        with tempfile.TemporaryDirectory() as raw:
            row = valid_case()
            row.pop("split")
            row.pop("source")
            row.pop("review_status")
            row.pop("provenance")
            path = self.write_rows(Path(raw), [row])
            report = MODULE.validate_datasets([path], "legacy")
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["split_counts"], {"tune": 1})

    def test_enforces_batch_coverage(self):
        with tempfile.TemporaryDirectory() as raw:
            path = self.write_rows(Path(raw), [valid_case()])
            report = MODULE.validate_datasets(
                [path],
                "candidate",
                expected_count=2,
                required_tag_counts={"A": 1},
                required_routes=["skill"],
            )
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("expected 2 cases" in item for item in report["errors"]))
        self.assertTrue(any("required tag A" in item for item in report["errors"]))
        self.assertTrue(any("required route" in item for item in report["errors"]))

    def test_rejects_reference_duplicates_and_wrong_batch_metadata(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            candidate = self.write_rows(directory, [valid_case()])
            reference = directory / "reference.jsonl"
            reference.write_text(
                json.dumps({"case_id": "intent-old-001", "query": "联网查资料，然后总结"}, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            report = MODULE.validate_datasets(
                [candidate],
                "candidate",
                expected_count=1,
                required_difficulty_counts={"easy": 1},
                case_id_prefix="intent-s3b-",
                required_source="expected-source",
                dedupe_reference_paths=[reference],
            )
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("query duplicates a reference" in item for item in report["errors"]))
        self.assertTrue(any("missing expected case_id" in item for item in report["errors"]))
        self.assertTrue(any("source must be" in item for item in report["errors"]))
        self.assertTrue(any("required difficulty" in item for item in report["errors"]))


if __name__ == "__main__":
    unittest.main()
