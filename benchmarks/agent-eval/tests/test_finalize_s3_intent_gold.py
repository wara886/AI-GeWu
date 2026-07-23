from __future__ import annotations

import importlib.util
import sys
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


FINALIZER = load_module("test_s3_gold_finalizer", ROOT / "scripts" / "finalize_s3_intent_gold.py")


class FinalizeS3IntentGoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adjudicated, cls.report = FINALIZER.build_adjudicated_cases(
            ROOT / "inbox" / "claude_s3_intent_batch_a_20260723.jsonl",
            ROOT / "reviews" / "reviewer_a_s3_intent_batch_a_20260723.jsonl",
            ROOT / "inbox" / "reviewer_b_s3_intent_batch_a_20260723.jsonl",
            ROOT / "reviews" / "s3_intent_batch_a_disagreements_20260723.jsonl",
            ROOT / "reviews" / "s3_intent_batch_a_deterministic_adjudication_20260723.jsonl",
            ROOT / "reviews" / "reviewer_c_codex_s3_intent_batch_a_7_20260723.json",
            ROOT / "reviews" / "reviewer_c_codex_s3_intent_guard_090_20260723.json",
            ROOT / "scripts" / "validate_intent_suite.py",
        )

    def test_adjudication_covers_all_candidates(self):
        self.assertEqual(len(self.adjudicated), 120)
        self.assertEqual(self.report["method_counts"]["ab_agreement"], 97)
        self.assertEqual(self.report["method_counts"]["deterministic_scope_rule"], 16)
        self.assertEqual(self.report["method_counts"]["isolated_reviewer_c"], 7)

    def test_order_guard_is_preserved(self):
        row = next(item for item in self.adjudicated if item["case_id"] == "intent-s3a-090")
        self.assertEqual(row["expected_guards"][0]["predicate"], "order_is_cancellable")
        self.assertEqual(row["expected_guards"][0]["on_false"], "skip_target")

    def test_freeze_is_balanced_and_reproducible(self):
        splits_a, dropped_a = FINALIZER.freeze_splits(
            self.adjudicated, ROOT / "scripts" / "validate_intent_suite.py"
        )
        splits_b, dropped_b = FINALIZER.freeze_splits(
            self.adjudicated, ROOT / "scripts" / "validate_intent_suite.py"
        )
        self.assertEqual({name: len(rows) for name, rows in splits_a.items()}, {
            "tune": 40,
            "validation": 30,
            "final": 30,
        })
        self.assertEqual(dropped_a, dropped_b)
        self.assertEqual(
            [[row["case_id"] for row in splits_a[name]] for name in splits_a],
            [[row["case_id"] for row in splits_b[name]] for name in splits_b],
        )
        for rows in splits_a.values():
            category_counts = {category: 0 for category in "ABCDEFGHIJ"}
            for row in rows:
                category_counts[row["tags"][0]] += 1
            self.assertIn(set(category_counts.values()), ({4}, {3}))
        self.assertIn(
            "intent-s3a-090",
            {row["case_id"] for row in splits_a["tune"]},
        )
        self.assertFalse(any(row["expected_guards"] for row in splits_a["validation"]))
        self.assertFalse(any(row["expected_guards"] for row in splits_a["final"]))


if __name__ == "__main__":
    unittest.main()
