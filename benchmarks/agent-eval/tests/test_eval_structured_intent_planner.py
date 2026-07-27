from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_ROOT))
SCRIPT = SCRIPT_ROOT / "eval_structured_intent_planner.py"
SPEC = importlib.util.spec_from_file_location("test_eval_structured_intent_planner_module", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FakeMessage:
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content


class RepairingClient:
    def __init__(self):
        self.calls = 0
        self.cfg = SimpleNamespace(llm_model="fake-model")

    def chat_json(self, messages, system_prompt="", *, max_completion_tokens=4096):
        self.calls += 1
        intent = {
            "id": "i1",
            "source_quotes": ["查官网"],
            "route": "web",
            "dependencies": [],
            "constraints": [],
            "requires_confirmation": False,
        }
        if self.calls == 1:
            intent.pop("requires_confirmation")
        return json.dumps({
            "plans": [{
                "plan_key": "p1",
                "intents": [intent],
                "global_constraints": [],
                "guards": [],
                "needs_clarification": False,
            }]
        }, ensure_ascii=False)


class EvalStructuredPlannerTests(unittest.TestCase):
    def test_repaired_single_item_is_cached_with_original_query(self):
        client = RepairingClient()
        original_loader = MODULE._load_client
        MODULE._load_client = lambda: (
            client,
            FakeMessage,
            SimpleNamespace(llm_model="fake-model", llm_provider="fake"),
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cache_path = Path(tmp) / "cache.json"
                plans, cache = MODULE.build_plans(
                    [{"case_id": "intent-test-001", "query": "查官网"}],
                    cache_path,
                    batch_size=1,
                    max_tokens=1024,
                    refresh=True,
                )
                self.assertIn("intent-test-001", plans)
                self.assertIn("intent-test-001", cache["plans"])
                self.assertEqual(client.calls, 2)
        finally:
            MODULE._load_client = original_loader


if __name__ == "__main__":
    unittest.main()
