from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "eval_web_source_identity.py"
DATASET = ROOT / "data" / "frozen" / "web_source_identity_regression_v1.jsonl"
SPEC = importlib.util.spec_from_file_location("eval_web_source_identity", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_frozen_identity_regression_passes_without_network():
    cases = MODULE.load_cases(DATASET)
    with tempfile.TemporaryDirectory() as temporary:
        result = MODULE.evaluate_cases(cases, Path(temporary))

    assert result["status"] == "pass"
    assert result["case_count"] == 12
    assert result["passed"] == 12
    assert result["network_requests"] == 0
    assert result["final_split_executed"] is False


def test_identity_regression_reports_contract_mismatch():
    cases = MODULE.load_cases(DATASET)
    cases[0]["expected"]["cache_hit"] = False
    with tempfile.TemporaryDirectory() as temporary:
        result = MODULE.evaluate_cases(cases[:1], Path(temporary))

    assert result["status"] == "fail"
    assert result["failed"] == 1
    assert result["failures"][0]["case_id"] == "web-source-id-v1-001"


def test_identity_regression_rejects_non_regression_split():
    with tempfile.TemporaryDirectory() as temporary:
        dataset = Path(temporary) / "invalid.jsonl"
        dataset.write_text(
            '{"case_id":"forbidden","split":"final","store":{},"lookup":{},"expected":{}}\n',
            encoding="utf-8",
        )
        try:
            MODULE.load_cases(dataset)
        except ValueError as exc:
            assert "only regression split is allowed" in str(exc)
        else:
            raise AssertionError("final split must be rejected")
