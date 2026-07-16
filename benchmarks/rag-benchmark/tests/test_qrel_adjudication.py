import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "15_validate_adjudication.py"
SPEC = importlib.util.spec_from_file_location("validate_adjudication", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class AdjudicationValidationTest(unittest.TestCase):
    def _write(self, rows):
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / "adjudication.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(MODULE.FIELDS))
            writer.writeheader()
            writer.writerows(rows)
        return tmp, path

    def test_valid_resolved_row_is_ready_input(self):
        evidence = {"q1": {"current_labels": [{"chunk_id": "c1", "grade": 2}]}}
        tmp, path = self._write([{
            "qid": "q1", "adjudicator": "judge", "adjudication": "resolved",
            "final_relevant_chunks_json": json.dumps({"c1": 2}), "notes": "ok",
        }])
        try:
            parsed, issues = MODULE.validate_adjudication(path, evidence)
        finally:
            tmp.cleanup()
        self.assertEqual(issues, [])
        self.assertTrue(parsed["q1"]["valid"])

    def test_unknown_chunk_and_missing_qid_are_errors(self):
        evidence = {
            "q1": {"current_labels": [{"chunk_id": "c1", "grade": 2}]},
            "q2": {"current_labels": [{"chunk_id": "c2", "grade": 1}]},
        }
        tmp, path = self._write([{
            "qid": "q1", "adjudicator": "judge", "adjudication": "resolved",
            "final_relevant_chunks_json": json.dumps({"outside": 2}), "notes": "",
        }])
        try:
            _, issues = MODULE.validate_adjudication(path, evidence)
        finally:
            tmp.cleanup()
        self.assertEqual(
            {item["code"] for item in issues}, {"chunk_not_in_evidence", "missing_qid"}
        )

    def test_full_text_retry_embeds_complete_document(self):
        evidence = {"q1": {
            "query": "Q", "reference_answer": "A",
            "current_labels": [{"chunk_id": "c1", "doc_id": "d1", "grade": 2}],
        }}
        rows = MODULE.build_full_text_retry(
            [{"qid": "q1", "labels": {"c1": 2}, "notes": "more context"}],
            evidence,
            {"d1": {"title": "T", "text": "COMPLETE", "source_path": "p"}},
        )
        self.assertEqual(rows[0]["full_documents"][0]["text"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
