import os
import sys
import unittest


APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from internal.agent.compound_intent import plan_intents


class CompoundIntentPlannerTests(unittest.TestCase):
    def test_single_goal_is_not_over_decomposed(self):
        plan = plan_intents("联网搜索 FastAPI Depends 的作用，并给出官方来源链接。")

        self.assertFalse(plan.is_compound)
        self.assertEqual([item.route for item in plan.intents], ["web"])
        self.assertIn("cite_sources", plan.global_constraints)

    def test_parallel_goals_have_no_dependency(self):
        plan = plan_intents("记住我偏好深蓝色，同时告诉我杭州天气。")

        self.assertTrue(plan.is_compound)
        self.assertEqual([item.route for item in plan.intents], ["memory", "tool"])
        self.assertEqual(plan.intents[1].dependencies, ())
        self.assertTrue(plan.intents[1].parallelizable)

    def test_serial_goals_create_dependency_edge(self):
        plan = plan_intents("从知识库解释 CPC，然后联网核验它的最大聚光比公式。")

        self.assertEqual([item.route for item in plan.intents], ["rag", "web"])
        self.assertEqual(plan.intents[1].dependencies, ("i1",))
        self.assertFalse(plan.intents[1].parallelizable)

    def test_control_clause_is_constraint_not_task(self):
        plan = plan_intents("请基于上传文档说明 DiskANN 参数；查不到就明确说查不到。")

        self.assertEqual(len(plan.intents), 1)
        self.assertEqual(plan.intents[0].route, "rag")
        self.assertIn("explicit_uncertainty", plan.global_constraints)

    def test_dry_run_blocks_confirmation_and_records_constraints(self):
        plan = plan_intents("使用论文下载 skill 预演，不要真正下载。")

        self.assertEqual(plan.intents[0].route, "skill")
        self.assertIn("dry_run", plan.global_constraints)
        self.assertIn("no_download", plan.global_constraints)
        self.assertFalse(plan.intents[0].requires_confirmation)

    def test_irreversible_action_requires_confirmation(self):
        plan = plan_intents("删除任务A，然后重新创建一个同名任务。")

        self.assertEqual(len(plan.intents), 2)
        self.assertTrue(plan.intents[0].requires_confirmation)
        self.assertEqual(plan.intents[1].dependencies, ("i1",))
        self.assertIn("confirmation_required_before_side_effect", plan.warnings)

    def test_pronoun_is_resolved_from_previous_task(self):
        plan = plan_intents("查订单A，然后把它退了。")

        self.assertEqual(len(plan.intents), 2)
        self.assertIn("订单A", plan.intents[1].objective)
        self.assertFalse(plan.intents[1].needs_context)
        self.assertTrue(plan.intents[1].requires_confirmation)

    def test_unbound_pronoun_requests_clarification(self):
        plan = plan_intents("把它删了。")

        self.assertTrue(plan.needs_clarification)
        self.assertTrue(plan.intents[0].needs_context)
        self.assertTrue(plan.intents[0].requires_confirmation)

    def test_noun_list_is_not_treated_as_multiple_tasks(self):
        plan = plan_intents("给我列出 CPC 的定义、公式以及应用场景。")

        self.assertEqual(len(plan.intents), 1)

    def test_image_and_audio_routes_are_reserved_for_multimodal(self):
        image_plan = plan_intents("读取这张图片并解释其中的公式。")
        audio_plan = plan_intents("把这段语音转成 Markdown，并总结三点。")

        self.assertEqual(image_plan.intents[0].route, "multimodal")
        self.assertEqual(audio_plan.intents[0].route, "multimodal")
        self.assertIn("output_markdown", audio_plan.global_constraints)

    def test_explicit_output_formats_are_global_constraints(self):
        table_plan = plan_intents("执行命令查看 CPU 占用，按表格汇总。")
        markdown_plan = plan_intents("提取视频步骤并整理为 Markdown。")
        word_plan = plan_intents("归纳内部报告并输出 Word 报告。")

        self.assertIn("output_table", table_plan.global_constraints)
        self.assertIn("output_markdown", markdown_plan.global_constraints)
        self.assertIn("output_word", word_plan.global_constraints)

    def test_explicit_offline_knowledge_request_sets_both_vetoes(self):
        plan = plan_intents("从知识库找数据保留期，全程不要访问外网。")

        self.assertIn("no_network", plan.global_constraints)
        self.assertIn("knowledge_only", plan.global_constraints)

    def test_explicit_non_executing_language_sets_dry_run(self):
        plan = plan_intents("批量重命名文件，先别实际改名。")

        self.assertIn("dry_run", plan.global_constraints)


if __name__ == "__main__":
    unittest.main()
