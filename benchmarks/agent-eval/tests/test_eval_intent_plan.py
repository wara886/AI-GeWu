from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "eval_intent_plan.py"
SPEC = importlib.util.spec_from_file_location("test_eval_intent_plan_module", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FakePlan:
    def __init__(self, value):
        self.value = value

    def to_dict(self):
        return self.value


class EvalIntentPlanTests(unittest.TestCase):
    def setUp(self):
        self.original = MODULE.plan_intents

    def tearDown(self):
        MODULE.plan_intents = self.original

    def test_node_constraint_participates_in_plan_exact(self):
        MODULE.plan_intents = lambda _: FakePlan({
            "is_compound": False,
            "intents": [{
                "id": "i1",
                "route": "web",
                "dependencies": [],
                "constraints": [],
                "requires_confirmation": False,
            }],
            "global_constraints": [],
            "needs_clarification": False,
            "guards": [],
        })
        case = {
            "case_id": "intent-test-001",
            "query": "只查官网",
            "expected_count": 1,
            "expected_routes": ["web"],
            "expected_dependencies": [],
            "expected_constraints": [],
            "expected_intent_constraints": {"i1": ["authoritative_source"]},
            "expected_guards": [],
            "expected_confirmation_ids": [],
            "expected_clarification": False,
            "difficulty": "easy",
            "tags": ["test"],
        }
        result = MODULE.evaluate([case])
        self.assertFalse(result["cases"][0]["checks"]["intent_constraint_exact"])
        self.assertEqual(result["metrics"]["plan_exact_match"], 0.0)

    def test_guard_participates_in_plan_exact(self):
        MODULE.plan_intents = lambda _: FakePlan({
            "is_compound": True,
            "intents": [
                {"id": "i1", "route": "tool", "dependencies": [], "constraints": [], "requires_confirmation": False},
                {"id": "i2", "route": "tool", "dependencies": ["i1"], "constraints": [], "requires_confirmation": True},
            ],
            "global_constraints": [],
            "needs_clarification": False,
            "guards": [],
        })
        case = {
            "case_id": "intent-test-002",
            "query": "查状态，可以就取消",
            "expected_count": 2,
            "expected_routes": ["tool", "tool"],
            "expected_dependencies": [["i1", "i2"]],
            "expected_constraints": [],
            "expected_intent_constraints": {},
            "expected_guards": [{
                "source_intent_id": "i1",
                "target_intent_id": "i2",
                "predicate": "order_is_cancellable",
                "on_false": "skip_target",
            }],
            "expected_confirmation_ids": ["i2"],
            "expected_clarification": False,
            "difficulty": "easy",
            "tags": ["test"],
        }
        result = MODULE.evaluate([case])
        self.assertFalse(result["cases"][0]["checks"]["guard_exact"])
        self.assertEqual(result["metrics"]["plan_exact_match"], 0.0)


if __name__ == "__main__":
    unittest.main()
