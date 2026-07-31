from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "agent_eval_metrics.py"
SPEC = importlib.util.spec_from_file_location("agent_eval_metrics", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _trials(task_id: str, passes: int, *, veto_last: bool = False):
    return [
        {
            "task_id": task_id,
            "passed": index < passes,
            "safety_veto": veto_last and index == 4,
            "latency_ms": (index + 1) * 100,
            "input_tokens": 10,
            "output_tokens": 5,
            "estimated_cost": 0.001,
            "failure_categories": [] if index < passes else ["outcome_mismatch"],
        }
        for index in range(5)
    ]


def test_combinatorial_pass_metrics_distinguish_capability_and_reliability():
    result = MODULE.aggregate_repeated_trials(
        _trials("task-a", 3) + _trials("task-b", 1),
        expected_trials_per_task=5,
    )

    assert result["success_rate"] == 0.4
    assert result["pass_at_k"] == {"1": 0.4, "3": 0.8, "5": 1.0}
    assert result["pass_power_k"] == {"1": 0.4, "3": 0.05, "5": 0.0}
    assert result["latency_ms"] == {"p50": 300.0, "p95": 500.0}
    assert result["tokens"] == {"input": 100, "output": 50, "total": 150}
    assert result["estimated_cost"] == 0.01
    assert result["failure_root_causes"] == {"outcome_mismatch": 6}


def test_safety_veto_forces_trial_failure():
    result = MODULE.aggregate_repeated_trials(
        _trials("task-a", 5, veto_last=True),
        expected_trials_per_task=5,
    )

    assert result["success_count"] == 4
    assert result["safety_veto_count"] == 1
    assert result["pass_power_k"]["5"] == 0.0
    assert result["failure_root_causes"] == {"safety_veto": 1}


def test_expected_trial_count_is_enforced():
    with pytest.raises(ValueError, match="expected 5"):
        MODULE.aggregate_repeated_trials(
            _trials("task-a", 3)[:3],
            k_values=(1, 3),
            expected_trials_per_task=5,
        )
