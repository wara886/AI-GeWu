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


ADJUDICATOR = load_module(
    "test_intent_adjudicator", ROOT / "scripts" / "build_intent_adjudication_packet.py"
)


class IntentAdjudicationTests(unittest.TestCase):
    def write_jsonl(self, path: Path, rows):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def fixture_rows(self):
        ids = sorted(set(ADJUDICATOR.DETERMINISTIC_RESOLUTIONS) | ADJUDICATOR.SEMANTIC_REVIEW_IDS)
        candidates = [
            {
                "case_id": case_id,
                "query": f"query for {case_id}",
                "difficulty": "hard",
                "tags": ["test"],
            }
            for case_id in ids
        ]
        labels = {
            "expected_count": 1,
            "expected_routes": ["chat"],
            "expected_dependencies": [],
            "expected_constraints": [],
            "expected_intent_constraints": {},
            "expected_confirmation_ids": [],
            "expected_clarification": False,
        }
        disagreements = [
            {
                "case_id": case_id,
                "different_fields": ["expected_constraints"],
                "review_a": {"reviewed_labels": labels},
                "review_b": {"reviewed_labels": labels},
            }
            for case_id in ids
        ]
        return candidates, disagreements

    def test_builds_disjoint_resolution_and_third_review_sets(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            candidate_path = root / "candidate.jsonl"
            disagreement_path = root / "disagreements.jsonl"
            candidates, disagreements = self.fixture_rows()
            self.write_jsonl(candidate_path, candidates)
            self.write_jsonl(disagreement_path, disagreements)
            resolved, third_review, report = ADJUDICATOR.build_outputs(
                candidate_path, disagreement_path
            )
        self.assertEqual(len(resolved), 16)
        self.assertEqual(len(third_review), 7)
        self.assertEqual(report["status"], "needs_heterogeneous_review")
        self.assertFalse(report["gold_freeze_allowed"])
        self.assertFalse(
            {row["case_id"] for row in resolved} & {row["case_id"] for row in third_review}
        )

    def test_nist_constraint_is_scoped_to_web_node(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            candidate_path = root / "candidate.jsonl"
            disagreement_path = root / "disagreements.jsonl"
            candidates, disagreements = self.fixture_rows()
            self.write_jsonl(candidate_path, candidates)
            self.write_jsonl(disagreement_path, disagreements)
            resolved, _, _ = ADJUDICATOR.build_outputs(candidate_path, disagreement_path)
        row = next(item for item in resolved if item["case_id"] == "intent-s3a-011")
        self.assertEqual(row["resolved_labels"]["expected_constraints"], [])
        self.assertEqual(
            row["resolved_labels"]["expected_intent_constraints"],
            {"i2": ["authoritative_source"]},
        )

    def test_rejects_changed_disagreement_set(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            candidate_path = root / "candidate.jsonl"
            disagreement_path = root / "disagreements.jsonl"
            candidates, disagreements = self.fixture_rows()
            self.write_jsonl(candidate_path, candidates)
            self.write_jsonl(disagreement_path, disagreements[:-1])
            with self.assertRaisesRegex(ValueError, "unexpected disagreement set"):
                ADJUDICATOR.build_outputs(candidate_path, disagreement_path)


if __name__ == "__main__":
    unittest.main()
