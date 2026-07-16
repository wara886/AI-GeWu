import importlib.util
import json
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "16_freeze_v220_qrel.py"
SPEC = importlib.util.spec_from_file_location("freeze_v220_qrel", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class QrelFreezeTest(unittest.TestCase):
    def setUp(self):
        self.source = [
            {"qid": "q1", "relevant_chunks": {"c1": 2, "c2": 1}, "metadata": {}},
            {"qid": "q2", "relevant_chunks": {"c3": 2, "c4": 1}, "metadata": {}},
        ]

    def test_merge_overlays_only_the_full_text_retry(self):
        consensus = [{
            "qid": "q1", "final_relevant_chunks_json": json.dumps({"c1": 2}),
            "reviewer_a": "a", "reviewer_b": "b",
        }]
        adjudication = [{
            "qid": "q2", "adjudicator": "judge", "adjudication": "needs_full_text",
            "final_relevant_chunks_json": json.dumps({"c3": 1}), "notes": "retry",
        }]
        retry = [{
            "qid": "q2", "adjudicator": "judge", "adjudication": "resolved",
            "final_relevant_chunks_json": json.dumps({"c3": 2, "c4": 1}), "notes": "done",
        }]
        decisions, normalized, counts = MODULE.merge_decisions(
            self.source, consensus, adjudication, retry
        )
        self.assertEqual(decisions["q1"]["labels"], {"c1": 2})
        self.assertEqual(decisions["q2"]["labels"], {"c3": 2, "c4": 1})
        self.assertEqual(normalized[0]["adjudication"], "resolved")
        self.assertEqual(counts, {
            "query_count": 2, "exact_consensus": 1, "adjudicated": 1,
            "full_text_retries": 1,
        })

    def test_rejects_retry_set_that_does_not_match_unresolved_set(self):
        consensus = [{
            "qid": "q1", "final_relevant_chunks_json": json.dumps({"c1": 2}),
            "reviewer_a": "a", "reviewer_b": "b",
        }]
        adjudication = [{
            "qid": "q2", "adjudicator": "judge", "adjudication": "needs_full_text",
            "final_relevant_chunks_json": json.dumps({"c3": 1}), "notes": "retry",
        }]
        with self.assertRaisesRegex(ValueError, "retry qids must exactly match"):
            MODULE.merge_decisions(self.source, consensus, adjudication, [])

    def test_rejects_chunk_outside_reviewed_evidence(self):
        with self.assertRaisesRegex(ValueError, "outside reviewed evidence"):
            MODULE.parse_labels(json.dumps({"not-reviewed": 2}), qid="q1", allowed={"c1"})

    def test_final_rows_and_qrel_are_deterministic(self):
        decisions = {
            "q1": {
                "labels": {"c1": 2}, "reviewer_a": "a", "reviewer_b": "b",
                "source": "exact_consensus",
            },
            "q2": {
                "labels": {"c4": 1}, "adjudicator": "judge", "notes": "final",
                "source": "adjudication",
            },
        }
        first = MODULE.build_final_rows(self.source, decisions)
        second = MODULE.build_final_rows(first, decisions)
        self.assertEqual(MODULE.jsonl_bytes(first), MODULE.jsonl_bytes(second))
        self.assertEqual(MODULE.qrel_bytes(first), MODULE.qrel_bytes(second))
        self.assertTrue(first[0]["reviewed"])
        self.assertEqual(first[1]["metadata"]["review_status"], "frozen")


if __name__ == "__main__":
    unittest.main()
