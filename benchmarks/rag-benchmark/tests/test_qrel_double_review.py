import importlib.util
import csv
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "14_validate_double_review.py"
SPEC = importlib.util.spec_from_file_location("validate_double_review", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class DoubleReviewValidationTest(unittest.TestCase):
    def test_compare_keeps_only_exact_valid_consensus(self):
        evidence = {
            "q1": {"qid": "q1", "query": "Q1", "current_labels": [
                {"chunk_id": "c1", "grade": 2}, {"chunk_id": "c2", "grade": 1},
            ]},
            "q2": {"qid": "q2", "query": "Q2", "current_labels": [
                {"chunk_id": "c3", "grade": 2},
            ]},
        }
        review_a = {
            "q1": {"labels": {"c1": 2}, "reviewer": "a", "notes": "", "valid_labels": True},
            "q2": {"labels": {"c3": 2}, "reviewer": "a", "notes": "", "valid_labels": True},
        }
        review_b = {
            "q1": {"labels": {"c1": 2}, "reviewer": "b", "notes": "", "valid_labels": True},
            "q2": {"labels": {"c3": 1}, "reviewer": "b", "notes": "", "valid_labels": True},
        }

        metrics, disagreements, consensus = MODULE.compare_reviews(evidence, review_a, review_b)

        self.assertEqual(metrics["exact_label_agreement_count"], 1)
        self.assertEqual(metrics["adjudication_required_count"], 1)
        self.assertEqual([row["qid"] for row in consensus], ["q1"])
        self.assertEqual([row["qid"] for row in disagreements], ["q2"])

    def test_current_label_normalization_is_stable(self):
        row = {"current_labels": [
            {"chunk_id": "c1", "grade": 2.0},
            {"chunk_id": "c2", "grade": 1},
            {"chunk_id": "c0", "grade": 0},
        ]}
        self.assertEqual(MODULE._normalized_current_labels(row), {"c1": 2, "c2": 1})

    def test_consensus_csv_accepts_only_declared_fields(self):
        rows = [{
            "qid": "q1",
            "final_relevant_chunks_json": json.dumps({"c1": 2}),
            "reviewer_a": "a",
            "reviewer_b": "b",
        }]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "consensus.csv"
            MODULE._write_csv(
                output,
                rows,
                ["qid", "final_relevant_chunks_json", "reviewer_a", "reviewer_b"],
            )
            self.assertIn("q1", output.read_text(encoding="utf-8-sig"))

    def test_error_qids_are_deduplicated_and_reviewer_scoped(self):
        issues = [
            {"qid": "q2", "reviewer_suffix": "b", "severity": "error"},
            {"qid": "q2", "reviewer_suffix": "b", "severity": "error"},
            {"qid": "q1", "reviewer_suffix": "b", "severity": "error"},
            {"qid": "q3", "reviewer_suffix": "a", "severity": "error"},
            {"qid": "q4", "reviewer_suffix": "b", "severity": "warning"},
        ]
        self.assertEqual(MODULE._error_qids(issues, "b"), ["q1", "q2"])

    def test_label_list_is_safely_normalized(self):
        evidence = {
            "q1": {
                "qid": "q1",
                "current_labels": [{"chunk_id": "c1", "grade": 2}],
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            review = Path(tmp) / "retry.csv"
            with review.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "qid", "reviewer_b", "decision_b", "labels_b_json", "notes_b",
                ])
                writer.writeheader()
                writer.writerow({
                    "qid": "q1",
                    "reviewer_b": "b",
                    "decision_b": "accept",
                    "labels_b_json": json.dumps([{"chunk_id": "c1", "grade": 2}]),
                    "notes_b": "",
                })
            rows, issues = MODULE.load_review(
                review, evidence, reviewer_suffix="b", required_qids={"q1"}
            )
        self.assertEqual(rows["q1"]["labels"], {"c1": 2})
        self.assertTrue(rows["q1"]["valid_labels"])
        self.assertEqual([issue["code"] for issue in issues], ["labels_list_normalized"])


if __name__ == "__main__":
    unittest.main()
