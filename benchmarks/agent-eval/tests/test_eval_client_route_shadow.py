from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "eval_client_route_shadow.py"
SPEC = importlib.util.spec_from_file_location("eval_client_route_shadow", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_route_shadow_evaluator_rejects_final_split(tmp_path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"case_id":"x","query":"hello","split":"final"}\n', encoding="utf-8")

    try:
        MODULE._load_jsonl(dataset)
    except ValueError as exc:
        assert "sealed final" in str(exc)
    else:
        raise AssertionError("final split must be rejected")


def test_route_shadow_evaluator_reports_contract_mismatch():
    rows = [{
        "case_id": "x",
        "query": "解释 Docker",
        "request_context": {},
        "expected": {
            "effective_routes": ["web"],
            "context_conflicts": [],
            "effective_needs_clarification": False,
            "requires_confirmation": False,
        },
    }]

    result = MODULE.evaluate(rows)

    assert result["status"] == "fail"
    assert result["metrics"]["effective_route_exact"]["passed"] == 0
    assert result["final_split_executed"] is False
