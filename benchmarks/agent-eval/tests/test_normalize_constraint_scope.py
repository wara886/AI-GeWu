from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "structured_intent_planner.py"
SPEC = importlib.util.spec_from_file_location("test_normalize_constraint_scope_module", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def plan(intents, global_constraints=None):
    return MODULE.StructuredPlan({
        "intents": [
            {"id": nid, "route": "tool", "dependencies": [], "constraints": list(cons)}
            for nid, cons in intents
        ],
        "global_constraints": list(global_constraints or []),
        "guards": [],
        "needs_clarification": False,
    })


def normalize(intents, global_constraints=None):
    return MODULE.normalize_constraint_scope(plan(intents, global_constraints)).to_dict()


class NormalizeConstraintScopeTests(unittest.TestCase):
    def test_dry_run_on_sole_node_is_promoted_to_global(self):
        # intent-s3a-026: single node, the whole request is the dry run.
        result = normalize([("i1", ["dry_run"])])
        self.assertEqual(result["global_constraints"], ["dry_run"])
        self.assertEqual(result["intents"][0]["constraints"], [])
        self.assertEqual(result["parse_method"], "structured_llm_scope_normalized_v1")

    def test_dry_run_already_global_is_idempotent(self):
        # intent-s3a-036 shape: dry_run already global, output_markdown is B-class on a node.
        result = normalize(
            [("i1", []), ("i2", []), ("i3", ["output_markdown"])],
            global_constraints=["dry_run"],
        )
        self.assertEqual(result["global_constraints"], ["dry_run"])
        self.assertEqual(result["intents"][2]["constraints"], ["output_markdown"])

    def test_a_class_on_strict_subset_stays_node_scoped(self):
        # intent-s3a-034: no_download applies to the retrieval node only, not the memory node.
        result = normalize([("i1", ["no_download"]), ("i2", [])])
        self.assertEqual(result["global_constraints"], [])
        self.assertEqual(result["intents"][0]["constraints"], ["no_download"])
        self.assertEqual(result["intents"][1]["constraints"], [])

    def test_a_class_on_every_node_is_promoted(self):
        result = normalize([("i1", ["dry_run"]), ("i2", ["dry_run"])])
        self.assertEqual(result["global_constraints"], ["dry_run"])
        self.assertEqual(result["intents"][0]["constraints"], [])
        self.assertEqual(result["intents"][1]["constraints"], [])

    def test_b_class_constraint_is_never_promoted(self):
        # output_table is a deliverable-format (B-class) constraint; it must stay on its node
        # even when it is the only constraint on the sole node.
        result = normalize([("i1", ["output_table"])])
        self.assertEqual(result["global_constraints"], [])
        self.assertEqual(result["intents"][0]["constraints"], ["output_table"])

    def test_mixed_promotes_only_a_class(self):
        result = normalize([("i1", ["dry_run", "output_table"])])
        self.assertEqual(result["global_constraints"], ["dry_run"])
        self.assertEqual(result["intents"][0]["constraints"], ["output_table"])

    def test_global_a_class_is_stripped_from_nodes(self):
        # A constraint that is global must not also linger as a node constraint.
        result = normalize([("i1", ["no_network"]), ("i2", [])], global_constraints=["no_network"])
        self.assertEqual(result["global_constraints"], ["no_network"])
        self.assertEqual(result["intents"][0]["constraints"], [])

    def test_no_a_class_leaves_scope_unchanged(self):
        result = normalize([("i1", ["authoritative_source"]), ("i2", ["cite_sources"])])
        self.assertEqual(result["global_constraints"], [])
        self.assertEqual(result["intents"][0]["constraints"], ["authoritative_source"])
        self.assertEqual(result["intents"][1]["constraints"], ["cite_sources"])

    def test_input_plan_is_not_mutated(self):
        original = plan([("i1", ["dry_run"])])
        MODULE.normalize_constraint_scope(original)
        self.assertEqual(original.to_dict()["intents"][0]["constraints"], ["dry_run"])
        self.assertEqual(original.to_dict()["global_constraints"], [])

    def test_format_only_node_is_folded_into_its_dependency(self):
        original = MODULE.StructuredPlan({
            "original_query": "先从知识库找数据保留期，再写成表格",
            "is_compound": True,
            "intents": [
                {"id": "i1", "text": "从知识库找数据保留期", "route": "rag", "dependencies": [], "constraints": [], "parallelizable": True},
                {"id": "i2", "text": "写成表格", "route": "chat", "dependencies": ["i1"], "constraints": ["output_table"], "parallelizable": False},
            ],
            "global_constraints": [],
            "guards": [],
            "needs_clarification": False,
        })

        result = MODULE.normalize_task_boundaries(original).to_dict()

        self.assertEqual(len(result["intents"]), 1)
        self.assertEqual(result["intents"][0]["route"], "rag")
        self.assertEqual(result["intents"][0]["constraints"], ["output_table"])
        self.assertFalse(result["is_compound"])

    def test_substantive_comparison_node_is_preserved(self):
        original = MODULE.StructuredPlan({
            "intents": [
                {"id": "i1", "text": "查方案 A", "route": "web", "dependencies": [], "constraints": [], "parallelizable": True},
                {"id": "i2", "text": "比较两种方案并写成表格", "route": "chat", "dependencies": ["i1"], "constraints": ["output_table"], "parallelizable": False},
            ],
            "global_constraints": [],
            "guards": [],
            "needs_clarification": False,
        })

        result = MODULE.normalize_task_boundaries(original).to_dict()

        self.assertEqual(len(result["intents"]), 2)
        self.assertEqual(result["intents"][1]["constraints"], ["output_table"])

    def test_global_output_constraint_moves_to_last_producer(self):
        original = MODULE.StructuredPlan({
            "intents": [{"id": "i1", "text": "生成摘要", "route": "chat", "dependencies": [], "constraints": [], "parallelizable": True}],
            "global_constraints": ["output_word"],
            "guards": [],
            "needs_clarification": False,
        })

        result = MODULE.normalize_task_boundaries(original).to_dict()

        self.assertEqual(result["global_constraints"], [])
        self.assertEqual(result["intents"][0]["constraints"], ["output_word"])


if __name__ == "__main__":
    unittest.main()
