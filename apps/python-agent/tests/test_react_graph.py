import json
import threading
import time
import unittest
from types import SimpleNamespace

from internal.agent.agent import UnifiedAgent
from internal.promptctx.promptctx import TaskMemBuffer, ToolStateTracker
from internal.runtime import GraphNode, NodeStatus, TaskGraph
from internal.tools.tools import Tool, ToolExecutor


class PlannerLLM:
    def __init__(self, plan, *, replan=None):
        self.plan = plan
        self.replan = [] if replan is None else replan
        self.prompts = []

    def chat(self, messages, system_prompt=""):
        prompt = messages[-1].content
        self.prompts.append((system_prompt, prompt))
        if "工具 DAG" in prompt:
            return json.dumps(self.plan, ensure_ascii=False)
        if "需要重规划" in prompt:
            return json.dumps(self.replan, ensure_ascii=False)
        return "两个工具结果已经综合完成。"


def make_agent(plan, tools, *, replan=None):
    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent.cfg = SimpleNamespace(
        graph_planner_enabled=True,
        graph_max_parallel=2,
        graph_race_timeout_ms=500,
        graph_enable_racing=True,
        graph_replan_enabled=True,
        graph_replan_after_layer=False,
        graph_replan_on_failed=True,
        graph_max_replan=1,
        step_timeout_ms=1000,
        retry_delay_ms=0,
        search_cost_per_request=0.0,
    )
    agent.llm = PlannerLLM(plan, replan=replan)
    agent.tool_executor = ToolExecutor(tools)
    agent.max_retries = 1
    agent.max_iterations = 2
    agent._request_local = threading.local()
    agent._cancel_event = threading.Event()
    agent._runtime_state = None
    agent._task_mem = TaskMemBuffer(max_items=20)
    agent._tool_tracker = ToolStateTracker(max_items=10)
    agent._activate_light_request_context = lambda user_id="default_user": user_id
    agent._save_snapshot = lambda *args, **kwargs: None
    return agent


class ToolGraphPlannerTests(unittest.TestCase):
    def test_planner_marks_side_effect_tool_without_assuming_replay_safety(self):
        tool = Tool("exec_command", "执行", [], lambda _args: "ok", side_effecting=True)
        agent = make_agent(
            [{"id": "n1", "tool": "exec_command", "params": {"command": "echo ok"}, "depends_on": []}],
            [tool],
        )

        graph = agent._plan_tool_graph("执行命令", {tool.name: tool}, "")

        self.assertTrue(graph.nodes["n1"].side_effecting)
        self.assertEqual(graph.nodes["n1"].idempotency_key, "")

    def test_planner_rejects_tool_outside_selected_whitelist(self):
        allowed = Tool("safe_tool", "安全只读工具", [], lambda _args: "ok")
        agent = make_agent(
            [{"id": "n1", "tool": "exec_command", "params": {}, "depends_on": []}],
            [allowed],
        )
        graph = agent._plan_tool_graph("只调用安全工具", {allowed.name: allowed}, "")
        self.assertIsNone(graph)

    def test_planner_rejects_cycle_and_duplicate_ids(self):
        tool = Tool("lookup", "查询", [], lambda _args: "ok")
        tools_map = {tool.name: tool}
        cycle_agent = make_agent([
            {"id": "a", "tool": "lookup", "params": {}, "depends_on": ["b"]},
            {"id": "b", "tool": "lookup", "params": {}, "depends_on": ["a"]},
        ], [tool])
        self.assertIsNone(cycle_agent._plan_tool_graph("查询", tools_map, ""))

        duplicate_agent = make_agent([
            {"id": "a", "tool": "lookup", "params": {}, "depends_on": []},
            {"id": "a", "tool": "lookup", "params": {}, "depends_on": []},
        ], [tool])
        self.assertIsNone(duplicate_agent._plan_tool_graph("查询", tools_map, ""))

    def test_upstream_placeholder_is_resolved_without_eval(self):
        resolved = UnifiedAgent._resolve_graph_params(
            {"query": "总结 {{upstream.search}}", "limit": 3},
            {"search": "evidence"},
        )
        self.assertEqual(resolved, {"query": "总结 evidence", "limit": 3})

    def test_failure_replanner_can_append_whitelisted_fallback(self):
        primary = Tool("primary", "主来源", [], lambda _args: "")
        backup = Tool("backup", "备用来源", [], lambda _args: "ok")
        agent = make_agent([], [primary, backup], replan=[{
            "id": "r1",
            "tool": "backup",
            "params": {"query": "fallback"},
            "reason": "主来源失败后改用备用来源",
            "depends_on": ["n1"],
        }])
        graph = TaskGraph([GraphNode("n1", "主来源", "primary")])
        graph.nodes["n1"].status = NodeStatus.FAILED
        graph.nodes["n1"].error = "429"
        nodes = agent._replan_tool_graph(
            "node_failed",
            graph,
            graph.nodes["n1"],
            "查资料",
            {"primary": primary, "backup": backup},
            "",
        )
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0].executor, "backup")
        self.assertEqual(nodes[0].depends_on, ["n1"])


class ToolGraphExecutionTests(unittest.TestCase):
    def test_independent_tools_use_graph_runtime_parallelism(self):
        lock = threading.Lock()
        active = 0
        peak = 0

        def run_tool(name):
            def invoke(_args):
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.06)
                with lock:
                    active -= 1
                return name
            return invoke

        first = Tool("source_a", "来源 A", [{"name": "query", "type": "string"}], run_tool("A"))
        second = Tool("source_b", "来源 B", [{"name": "query", "type": "string"}], run_tool("B"))
        plan = [
            {"id": "n1", "tool": "source_a", "params": {"query": "x"}, "reason": "查 A", "depends_on": []},
            {"id": "n2", "tool": "source_b", "params": {"query": "x"}, "reason": "查 B", "depends_on": []},
        ]
        agent = make_agent(plan, [first, second])
        answer, steps, task = agent._run_react_with_tools(
            "同时查询两个独立来源",
            {first.name: first, second.name: second},
            "",
            [],
        )
        self.assertEqual(peak, 2)
        self.assertEqual(task["execution"], "task_graph")
        self.assertEqual(task["status"], "completed")
        self.assertEqual(
            {node["status"] for node in task["graph"]["nodes"]},
            {"done"},
        )
        self.assertIn("两个工具结果已经综合完成", answer)
        self.assertEqual(len([step for step in steps if step.type == "Action"]), 2)

    def test_serial_react_does_not_start_tool_after_cancelled_thought(self):
        calls = []
        tool = Tool("lookup", "查询", [], lambda _args: calls.append("lookup") or "ok")
        agent = make_agent([], [tool])

        class CancelAfterThought:
            def chat(self, _messages, system_prompt=""):
                agent._current_cancel_event().set()
                return "Action: lookup()"

        agent.llm = CancelAfterThought()
        answer, _steps, task = agent._run_react_serial("查询", {"lookup": tool}, "", [])

        self.assertEqual(answer, "[已取消]")
        self.assertEqual(task["status"], "cancelled")
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
