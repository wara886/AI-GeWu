from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "benchmarks" / "agent-eval" / "scripts" / "run_product_capability_contract.py"
SPEC = importlib.util.spec_from_file_location("run_product_capability_contract", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_tune_contract_suite_covers_all_required_capabilities():
    tasks = MODULE.read_tasks(
        ROOT / "benchmarks" / "agent-eval" / "data" / "product_capability_contract_v1_tune.jsonl"
    )

    assert len(tasks) == 10
    covered = {
        tag
        for task in tasks
        for tag in task["capability_tags"]
    }
    assert MODULE.REQUIRED_CAPABILITIES <= covered
    assert all(task["split"] == "tune" for task in tasks)


def test_contract_runner_rejects_final_dataset_path(tmp_path):
    path = tmp_path / "final" / "tasks.jsonl"
    path.parent.mkdir()
    path.write_text(
        json.dumps({
            "task_id": "sealed",
            "split": "tune",
            "pytest_nodeids": ["tests/test_x.py"],
            "capability_tags": list(MODULE.REQUIRED_CAPABILITIES),
        }) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sealed final"):
        MODULE.read_tasks(path)


def test_contract_trial_emits_agent_eval_schema_shape(monkeypatch):
    monkeypatch.setattr(
        MODULE.subprocess,
        "run",
        lambda *args, **kwargs: type("Result", (), {"returncode": 0, "stdout": "1 passed", "stderr": ""})(),
    )
    row = MODULE.run_trial(
        {
            "task_id": "contract-one",
            "instruction": "verify",
            "capability_tags": ["tool_execution"],
            "pytest_nodeids": ["tests/test_example.py"],
            "rubric": {},
        },
        1,
        timeout_seconds=10,
        agent_version="test",
    )

    assert row["suite"]["split"] == "tune"
    assert row["score"]["passed"] is True
    assert row["trajectory"][0]["kind"] == "state"
    assert row["failure_categories"] == []
