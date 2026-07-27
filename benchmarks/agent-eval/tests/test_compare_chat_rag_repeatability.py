import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "benchmarks" / "agent-eval" / "scripts" / "compare_chat_rag_repeatability.py"
spec = importlib.util.spec_from_file_location("compare_chat_rag_repeatability", SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
assert spec.loader is not None
spec.loader.exec_module(module)


def _report(success_rate, pass_power_5, *, task_hash="same"):
    route = {
        "success_rate": success_rate,
        "pass_power_k": {"5": pass_power_5},
        "latency_ms": {"p95": 100.0},
    }
    return {
        "status": "completed",
        "tasks_sha256": task_hash,
        "aggregate": {
            "success_rate": success_rate,
            "pass_at_k": {"5": success_rate},
            "pass_power_k": {"5": pass_power_5},
            "safety_veto_count": 0,
            "per_task": [{"pass_power_k": {"5": pass_power_5}}],
        },
        "by_route": {"chat": route, "rag": route},
    }


def test_compare_accepts_a_stable_non_regressing_candidate():
    result = module.compare_reports(_report(0.75, 0.75), _report(1.0, 1.0))

    assert result["status"] == "accepted"
    assert result["product_route_fix_allowed"] is True
    assert result["structured_planner_takeover_allowed"] is False


def test_compare_rejects_different_task_suites():
    with pytest.raises(ValueError, match="same frozen Task suite"):
        module.compare_reports(_report(1.0, 1.0, task_hash="a"), _report(1.0, 1.0, task_hash="b"))
