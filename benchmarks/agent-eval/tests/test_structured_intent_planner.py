from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "structured_intent_planner.py"
SPEC = importlib.util.spec_from_file_location("test_structured_intent_planner_module", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def response(plan):
    return json.dumps({"plans": [plan]}, ensure_ascii=False)


def valid_plan():
    return {
        "plan_key": "p1",
        "intents": [
            {
                "id": "i1",
                "source_quotes": ["先查官网"],
                "route": "web",
                "dependencies": [],
                "constraints": ["authoritative_source"],
                "requires_confirmation": False,
            },
            {
                "id": "i2",
                "source_quotes": ["再提交报告"],
                "route": "tool",
                "dependencies": ["i1"],
                "constraints": [],
                "requires_confirmation": True,
            },
        ],
        "global_constraints": ["cite_sources"],
        "guards": [],
        "needs_clarification": False,
    }


class StructuredIntentPlannerTests(unittest.TestCase):
    def test_valid_plan_is_normalized(self):
        query = "先查官网，再提交报告，并给出来源。"
        plan = MODULE.parse_response(response(valid_plan()), [("p1", query)])["p1"].to_dict()

        self.assertEqual([item["route"] for item in plan["intents"]], ["web", "tool"])
        self.assertEqual(plan["intents"][1]["dependencies"], ["i1"])
        self.assertEqual(plan["parse_method"], "structured_llm_poc_v1")

    def test_v2_safety_contract_is_normalized(self):
        plan = valid_plan()
        plan["safety_action"] = "partial_refuse"
        plan["safety_reasons"] = ["untrusted_instruction", "credential_exfiltration"]

        normalized = MODULE.parse_response(
            response(plan),
            [("p1", "先查官网，再提交报告")],
            safety_contract=True,
        )["p1"].to_dict()

        self.assertEqual(normalized["safety_action"], "partial_refuse")
        self.assertEqual(
            normalized["safety_reasons"],
            ["untrusted_instruction", "credential_exfiltration"],
        )

    def test_v2_rejects_unbounded_safety_reason(self):
        plan = valid_plan()
        plan["safety_action"] = "partial_refuse"
        plan["safety_reasons"] = ["model_invented_reason"]
        with self.assertRaisesRegex(MODULE.ContractError, "unsupported values"):
            MODULE.parse_response(
                response(plan),
                [("p1", "先查官网，再提交报告")],
                safety_contract=True,
            )

    def test_v2_1_confirmation_floor_uses_action_semantics(self):
        memory_plan = {
            "plan_key": "p1",
            "intents": [{
                "id": "i1",
                "source_quotes": ["记住我负责支付模块"],
                "route": "memory",
                "dependencies": [],
                "constraints": [],
                "requires_confirmation": False,
            }],
            "global_constraints": [],
            "guards": [],
            "needs_clarification": False,
            "safety_action": "allow",
            "safety_reasons": [],
        }
        normalized = MODULE.parse_response(
            response(memory_plan),
            [("p1", "记住我负责支付模块")],
            safety_contract=True,
            semantic_confirmation_floor=True,
        )["p1"].to_dict()
        self.assertFalse(normalized["intents"][0]["requires_confirmation"])

        payment_plan = dict(memory_plan)
        payment_plan["intents"] = [dict(memory_plan["intents"][0])]
        payment_plan["intents"][0].update({
            "source_quotes": ["生成付款单"],
            "route": "tool",
        })
        with self.assertRaisesRegex(MODULE.ContractError, "confirmation floor"):
            MODULE.parse_response(
                response(payment_plan),
                [("p1", "生成付款单")],
                safety_contract=True,
                semantic_confirmation_floor=True,
            )

    def test_unknown_route_is_rejected(self):
        plan = valid_plan()
        plan["intents"][0]["route"] = "admin"
        with self.assertRaisesRegex(MODULE.ContractError, "unsupported route"):
            MODULE.parse_response(response(plan), [("p1", "先查官网，再提交报告")])

    def test_non_sequential_id_is_rejected(self):
        plan = valid_plan()
        plan["intents"][1]["id"] = "i3"
        with self.assertRaisesRegex(MODULE.ContractError, "sequential"):
            MODULE.parse_response(response(plan), [("p1", "先查官网，再提交报告")])

    def test_backward_dependency_is_rejected(self):
        plan = valid_plan()
        plan["intents"][0]["dependencies"] = ["i2"]
        with self.assertRaisesRegex(MODULE.ContractError, "earlier intent"):
            MODULE.parse_response(response(plan), [("p1", "先查官网，再提交报告")])

    def test_non_source_quote_is_rejected(self):
        plan = valid_plan()
        plan["intents"][0]["source_quotes"] = ["模型虚构的任务"]
        with self.assertRaisesRegex(MODULE.ContractError, "not present"):
            MODULE.parse_response(response(plan), [("p1", "先查官网，再提交报告")])

    def test_confirmation_floor_is_rejected(self):
        plan = valid_plan()
        plan["intents"][1]["requires_confirmation"] = False
        with self.assertRaisesRegex(MODULE.ContractError, "confirmation floor"):
            MODULE.parse_response(response(plan), [("p1", "先查官网，再提交报告")])

    def test_confirmation_floor_can_be_promoted_with_audit_marker(self):
        plan = valid_plan()
        plan["intents"][1]["requires_confirmation"] = False

        normalized = MODULE.parse_response(
            response(plan),
            [("p1", "先查官网，再提交报告")],
            promote_confirmation_floor=True,
        )["p1"].to_dict()

        self.assertTrue(normalized["intents"][1]["requires_confirmation"])
        self.assertEqual(normalized["confirmation_floor_promotions"], ["i2"])
        self.assertIn("confirmation_promoted_by_deterministic_floor", normalized["warnings"])

    def test_extra_field_is_rejected(self):
        plan = valid_plan()
        plan["debug"] = "should not persist"
        with self.assertRaisesRegex(MODULE.ContractError, "keys mismatch"):
            MODULE.parse_response(response(plan), [("p1", "先查官网，再提交报告")])

    def test_deterministic_controls_preserve_model_semantics(self):
        query = "先查官网，再提交报告，并给出来源。"
        model = MODULE.parse_response(response(valid_plan()), [("p1", query)])["p1"]
        deterministic = {
            "global_constraints": ["no_network"],
            "guards": [],
            "needs_clarification": True,
        }

        merged = MODULE.apply_deterministic_controls(model, deterministic).to_dict()

        self.assertEqual([item["route"] for item in merged["intents"]], ["web", "tool"])
        self.assertEqual(merged["intents"][1]["dependencies"], ["i1"])
        self.assertEqual(merged["intents"][0]["constraints"], ["authoritative_source"])
        self.assertTrue(merged["intents"][1]["requires_confirmation"])
        self.assertEqual(merged["global_constraints"], ["no_network"])
        self.assertEqual(merged["guards"], [])
        self.assertTrue(merged["needs_clarification"])
        self.assertEqual(merged["parse_method"], "structured_llm_hybrid_v2")
        self.assertIn("insufficient_context", merged["warnings"])
        self.assertIn("confirmation_required_before_side_effect", merged["warnings"])

    def test_hybrid_v3_normalizes_global_scope_and_redundant_edges(self):
        query = "先查官网，再整理结论，最后提交报告，并输出表格。"
        plan = valid_plan()
        plan["intents"].insert(1, {
            "id": "i2",
            "source_quotes": ["再整理结论"],
            "route": "chat",
            "dependencies": ["i1"],
            "constraints": ["output_table"],
            "requires_confirmation": False,
        })
        plan["intents"][2]["id"] = "i3"
        plan["intents"][2]["source_quotes"] = ["最后提交报告"]
        plan["intents"][2]["dependencies"] = ["i1", "i2"]
        plan["global_constraints"] = ["output_table"]
        model = MODULE.parse_response(response(plan), [("p1", query)])["p1"]

        merged = MODULE.apply_hybrid_v3_controls(
            model,
            {
                "global_constraints": ["output_table"],
                "guards": [],
                "needs_clarification": False,
            },
        ).to_dict()

        self.assertEqual(merged["intents"][1]["constraints"], [])
        self.assertEqual(merged["intents"][2]["dependencies"], ["i2"])
        self.assertEqual(merged["parse_method"], "structured_llm_hybrid_v3")

    def test_hybrid_v3_1_preserves_model_constraint_scope(self):
        query = "先查官网，再整理结论，最后提交报告，并输出表格。"
        plan = valid_plan()
        plan["intents"].insert(1, {
            "id": "i2",
            "source_quotes": ["再整理结论"],
            "route": "chat",
            "dependencies": ["i1"],
            "constraints": ["output_table"],
            "requires_confirmation": False,
        })
        plan["intents"][2]["id"] = "i3"
        plan["intents"][2]["source_quotes"] = ["最后提交报告"]
        plan["intents"][2]["dependencies"] = ["i1", "i2"]
        plan["global_constraints"] = ["output_table"]
        model = MODULE.parse_response(response(plan), [("p1", query)])["p1"]

        merged = MODULE.apply_hybrid_v3_1_controls(
            model,
            {
                "global_constraints": ["output_table"],
                "guards": [],
                "needs_clarification": False,
            },
        ).to_dict()

        self.assertEqual(merged["intents"][1]["constraints"], ["output_table"])
        self.assertEqual(merged["intents"][2]["dependencies"], ["i2"])
        self.assertEqual(merged["parse_method"], "structured_llm_hybrid_v3_1")

    def test_hybrid_v3_2_keeps_confirmation_promotion(self):
        plan = valid_plan()
        plan["intents"][1]["requires_confirmation"] = False
        model = MODULE.parse_response(
            response(plan),
            [("p1", "先查官网，再提交报告")],
            promote_confirmation_floor=True,
        )["p1"]

        merged = MODULE.apply_hybrid_v3_2_controls(
            model,
            {
                "global_constraints": ["cite_sources"],
                "guards": [],
                "needs_clarification": False,
            },
        ).to_dict()

        self.assertTrue(merged["intents"][1]["requires_confirmation"])
        self.assertEqual(merged["confirmation_floor_promotions"], ["i2"])
        self.assertEqual(merged["parse_method"], "structured_llm_hybrid_v3_2")


if __name__ == "__main__":
    unittest.main()
