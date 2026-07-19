import threading
import time
import unittest

from internal.runtime.graph import (
    GraphCallResult,
    GraphCheckpointError,
    GraphNode,
    GraphRuntime,
    GraphRuntimeConfig,
    GraphValidationError,
    NodeStatus,
    TaskGraph,
    DEFAULT_EXECUTOR_VERSION,
    node_input_hash,
    result_receipt,
)


class TaskGraphTests(unittest.TestCase):
    def test_topological_levels_and_upstream_results(self):
        graph = TaskGraph([
            GraphNode("search", "检索", "search"),
            GraphNode("write", "撰写", "writer", depends_on=["search"]),
            GraphNode("review", "审查", "reviewer", depends_on=["write"]),
        ])
        self.assertEqual(graph.topological_levels(), [["search"], ["write"], ["review"]])
        graph.nodes["search"].status = NodeStatus.DONE
        graph.nodes["search"].result = "evidence"
        self.assertEqual(graph.upstream_results(graph.nodes["write"]), {"search": "evidence"})

    def test_rejects_missing_dependency_and_cycle(self):
        with self.assertRaises(GraphValidationError):
            TaskGraph([GraphNode("a", "A", "tool", depends_on=["missing"])])
        with self.assertRaises(GraphValidationError):
            TaskGraph([
                GraphNode("a", "A", "tool", depends_on=["b"]),
                GraphNode("b", "B", "tool", depends_on=["a"]),
            ])

    def test_add_nodes_rolls_back_invalid_patch(self):
        graph = TaskGraph([GraphNode("a", "A", "tool")])
        with self.assertRaises(GraphValidationError):
            graph.add_nodes([GraphNode("b", "B", "tool", depends_on=["missing"])])
        self.assertEqual(sorted(graph.nodes), ["a"])

    def test_round_trip_snapshot_preserves_terminal_state(self):
        graph = TaskGraph([
            GraphNode("done", "Done", "tool"),
            GraphNode("pending", "Pending", "tool", depends_on=["done"]),
        ])
        graph.nodes["done"].status = NodeStatus.DONE
        graph.nodes["done"].result = "kept"
        restored = TaskGraph.from_snapshot(graph.snapshot())
        self.assertEqual(restored.nodes["done"].status, NodeStatus.DONE)
        self.assertEqual(restored.nodes["done"].result, "kept")
        self.assertEqual([node.id for node in restored.ready_nodes()], ["pending"])


class GraphRuntimeTests(unittest.TestCase):
    def test_checkpoint_resume_skips_completed_side_effect_node(self):
        done = GraphNode(
            "write",
            "Write artifact",
            "writer",
            side_effecting=True,
            idempotency_key="write:artifact-1",
            status=NodeStatus.DONE,
            result="artifact.docx",
            attempt_count=1,
            receipt=result_receipt("artifact.docx"),
        )
        pending = GraphNode("review", "Review artifact", "reviewer", depends_on=["write"])
        done.input_hash = node_input_hash(done, {}, DEFAULT_EXECUTOR_VERSION)
        graph = TaskGraph([done, pending])
        checkpoint = GraphRuntime(graph, lambda *_: GraphCallResult(True, payload="unused")).checkpoint()
        called = []

        def execute(node, upstream, _cancel_event):
            called.append(node.id)
            return GraphCallResult(True, payload=upstream["write"])

        restored = GraphRuntime.from_checkpoint(checkpoint, execute)
        result = restored.execute()

        self.assertTrue(result.completed)
        self.assertEqual(called, ["review"])
        self.assertEqual(restored.graph.nodes["write"].result, "artifact.docx")
        self.assertEqual(restored.graph.nodes["write"].attempt_count, 1)

    def test_checkpoint_resume_resets_running_read_only_node(self):
        node = GraphNode("lookup", "Read source", "reader", status=NodeStatus.RUNNING, attempt_count=1)
        node.input_hash = node_input_hash(node, {}, DEFAULT_EXECUTOR_VERSION)
        checkpoint = GraphRuntime(TaskGraph([node]), lambda *_: GraphCallResult(True, payload="unused")).checkpoint()
        called = []

        restored = GraphRuntime.from_checkpoint(
            checkpoint,
            lambda current, _upstream, _cancel: called.append(current.id) or GraphCallResult(True, payload="source"),
        )
        restored.execute()

        self.assertEqual(called, ["lookup"])
        self.assertEqual(restored.graph.nodes["lookup"].status, NodeStatus.DONE)

    def test_checkpoint_rejects_unsafe_running_side_effect(self):
        node = GraphNode("send", "Send message", "mailer", side_effecting=True, status=NodeStatus.RUNNING)
        node.input_hash = node_input_hash(node, {}, DEFAULT_EXECUTOR_VERSION)
        checkpoint = GraphRuntime(TaskGraph([node]), lambda *_: GraphCallResult(True, payload="unused")).checkpoint()

        with self.assertRaisesRegex(GraphCheckpointError, "not safe to resume"):
            GraphRuntime.from_checkpoint(checkpoint, lambda *_: GraphCallResult(True, payload="sent"))

    def test_checkpoint_rejects_executor_version_and_fingerprint_mismatch(self):
        graph = TaskGraph([GraphNode("a", "A", "reader")])
        checkpoint = GraphRuntime(graph, lambda *_: GraphCallResult(True, payload="ok")).checkpoint()

        with self.assertRaisesRegex(GraphCheckpointError, "executor version mismatch"):
            GraphRuntime.from_checkpoint(checkpoint, lambda *_: GraphCallResult(True, payload="ok"), expected_executor_version="graph-executor-v2")

        tampered = dict(checkpoint)
        tampered["graph_fingerprint"] = "tampered"
        with self.assertRaisesRegex(GraphCheckpointError, "fingerprint mismatch"):
            GraphRuntime.from_checkpoint(tampered, lambda *_: GraphCallResult(True, payload="ok"))

    def test_side_effect_success_requires_receipt(self):
        graph = TaskGraph([GraphNode("write", "Write", "writer", side_effecting=True, idempotency_key="write:1")])
        runtime = GraphRuntime(
            graph,
            lambda *_: GraphCallResult(True, payload="written"),
            config=GraphRuntimeConfig(max_attempts=3),
        )

        result = runtime.execute()

        self.assertTrue(result.completed)
        self.assertEqual(graph.nodes["write"].status, NodeStatus.FAILED)
        self.assertEqual(graph.nodes["write"].attempt_count, 1)
        self.assertIn("no receipt", graph.nodes["write"].error)

    def test_same_level_runs_in_parallel_with_bounded_workers(self):
        lock = threading.Lock()
        active = 0
        peak = 0

        def execute(node, upstream, cancel_event):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.04)
            with lock:
                active -= 1
            return GraphCallResult(True, payload=node.id)

        graph = TaskGraph([GraphNode(str(i), str(i), "tool") for i in range(4)])
        result = GraphRuntime(graph, execute, config=GraphRuntimeConfig(max_parallel=2)).execute()
        self.assertTrue(result.completed)
        self.assertEqual(peak, 2)
        self.assertCountEqual(result.observations, ["0", "1", "2", "3"])

    def test_race_group_uses_first_success_and_skips_slower_node(self):
        events = []

        def execute(node, upstream, cancel_event):
            if node.id == "fast":
                time.sleep(0.01)
            elif cancel_event.wait(0.15):
                return GraphCallResult(False, error="race cancelled")
            return GraphCallResult(True, payload=node.id)

        graph = TaskGraph([
            GraphNode("fast", "快速源", "source-a", race_group="search"),
            GraphNode("slow", "慢速源", "source-b", race_group="search"),
            GraphNode("answer", "合成", "writer", depends_on=["fast", "slow"]),
        ])

        def execute_with_answer(node, upstream, cancel_event):
            if node.id == "answer":
                return GraphCallResult(True, payload="|".join(upstream.values()))
            return execute(node, upstream, cancel_event)

        result = GraphRuntime(
            graph,
            execute_with_answer,
            config=GraphRuntimeConfig(max_parallel=2, race_timeout_ms=500),
            on_event=lambda name, payload: events.append((name, payload)),
        ).execute()
        self.assertEqual(graph.nodes["fast"].status, NodeStatus.DONE)
        self.assertEqual(graph.nodes["slow"].status, NodeStatus.SKIPPED)
        self.assertEqual(graph.nodes["answer"].status, NodeStatus.DONE)
        self.assertEqual(graph.nodes["answer"].result, "fast")
        self.assertTrue(any(name == "race_won" and payload["winner"] == "fast" for name, payload in events))
        self.assertTrue(result.completed)
        time.sleep(0.18)
        self.assertEqual(graph.nodes["slow"].status, NodeStatus.SKIPPED)
        self.assertEqual(graph.nodes["slow"].result, "")

    def test_pre_cancelled_runtime_marks_nodes_cancelled(self):
        cancel = threading.Event()
        cancel.set()
        graph = TaskGraph([GraphNode("a", "A", "tool")])
        result = GraphRuntime(
            graph,
            lambda *_: GraphCallResult(True, payload="should not run"),
            cancel_event=cancel,
        ).execute()
        self.assertTrue(result.interrupted)
        self.assertEqual(graph.nodes["a"].status, NodeStatus.CANCELLED)

    def test_retryable_failure_retries_but_non_retryable_stops(self):
        calls = {"retry": 0, "fatal": 0}

        def execute(node, upstream, cancel_event):
            calls[node.id] += 1
            if node.id == "retry" and calls[node.id] == 1:
                return GraphCallResult(False, error="temporary", retryable=True)
            if node.id == "fatal":
                return GraphCallResult(False, error="bad params", retryable=False)
            return GraphCallResult(True, payload="ok")

        graph = TaskGraph([
            GraphNode("retry", "Retry", "tool"),
            GraphNode("fatal", "Fatal", "tool"),
        ])
        GraphRuntime(
            graph,
            execute,
            config=GraphRuntimeConfig(max_attempts=3, retry_delay_ms=0),
        ).execute()
        self.assertEqual(calls, {"retry": 2, "fatal": 1})
        self.assertEqual(graph.nodes["retry"].status, NodeStatus.DONE)
        self.assertEqual(graph.nodes["retry"].retry_count, 1)
        self.assertEqual(graph.nodes["fatal"].status, NodeStatus.FAILED)

    def test_step_timeout_settles_once_without_background_retry(self):
        calls = 0

        def execute(node, upstream, cancel_event):
            nonlocal calls
            calls += 1
            time.sleep(0.04)
            return GraphCallResult(True, payload="late")

        graph = TaskGraph([GraphNode("slow", "Slow", "tool")])
        started = time.monotonic()
        GraphRuntime(
            graph,
            execute,
            config=GraphRuntimeConfig(step_timeout_ms=5, max_attempts=2, retry_delay_ms=0),
        ).execute()
        elapsed = time.monotonic() - started
        self.assertEqual(calls, 1)
        self.assertGreaterEqual(elapsed, 0.035)
        self.assertEqual(graph.nodes["slow"].status, NodeStatus.FAILED)
        self.assertEqual(graph.nodes["slow"].retry_count, 0)
        self.assertIn("timed out", graph.nodes["slow"].error)
        snapshot = graph.snapshot()
        time.sleep(0.05)
        self.assertEqual(graph.snapshot(), snapshot)

    def test_race_timeout_cancels_and_freezes_terminal_state(self):
        calls = []

        def execute(node, upstream, cancel_event):
            calls.append(node.id)
            time.sleep(0.04)
            return GraphCallResult(True, payload=f"late-{node.id}")

        graph = TaskGraph([
            GraphNode("r1", "Race 1", "source-a", race_group="search"),
            GraphNode("r2", "Race 2", "source-b", race_group="search"),
        ])
        started = time.monotonic()
        GraphRuntime(
            graph,
            execute,
            config=GraphRuntimeConfig(max_parallel=2, race_timeout_ms=5, step_timeout_ms=500),
        ).execute()
        elapsed = time.monotonic() - started

        self.assertCountEqual(calls, ["r1", "r2"])
        self.assertGreaterEqual(elapsed, 0.035)
        self.assertEqual(graph.nodes["r1"].status, NodeStatus.FAILED)
        self.assertEqual(graph.nodes["r2"].status, NodeStatus.FAILED)
        snapshot = graph.snapshot()
        time.sleep(0.06)
        self.assertEqual(graph.snapshot(), snapshot)

    def test_failure_replan_adds_fallback_node_and_persists_graph_snapshot(self):
        events = []
        snapshots = []

        def execute(node, upstream, cancel_event):
            if node.id == "primary":
                return GraphCallResult(False, error="source unavailable", retryable=False)
            return GraphCallResult(True, payload="fallback evidence")

        def replan(reason, graph, failed):
            self.assertEqual(reason, "node_failed")
            self.assertEqual(failed.id, "primary")
            return [GraphNode("fallback", "替代检索", "backup", depends_on=["primary"])]

        graph = TaskGraph([GraphNode("primary", "主检索", "source")])
        result = GraphRuntime(
            graph,
            execute,
            config=GraphRuntimeConfig(
                max_attempts=1,
                replan_enabled=True,
                replan_on_failed=True,
                max_replan=1,
            ),
            replanner=replan,
            on_event=lambda name, payload: events.append((name, payload)),
            on_snapshot=snapshots.append,
        ).execute()
        self.assertEqual(graph.nodes["primary"].status, NodeStatus.FAILED)
        self.assertEqual(graph.nodes["fallback"].status, NodeStatus.DONE)
        self.assertIn("fallback evidence", result.observations)
        self.assertTrue(any(name == "replan" for name, _ in events))
        self.assertTrue(snapshots)
        self.assertTrue(any(node["id"] == "fallback" for node in snapshots[-1]["graph"]["nodes"]))

    def test_invalid_replan_patch_is_rejected_without_corrupting_graph(self):
        events = []

        def execute(node, upstream, cancel_event):
            return GraphCallResult(False, error="failed", retryable=False)

        def replan(reason, graph, failed):
            return [GraphNode("bad", "Bad", "tool", depends_on=["missing"])]

        graph = TaskGraph([GraphNode("primary", "Primary", "tool")])
        GraphRuntime(
            graph,
            execute,
            config=GraphRuntimeConfig(max_attempts=1, replan_enabled=True, max_replan=1),
            replanner=replan,
            on_event=lambda name, payload: events.append((name, payload)),
        ).execute()
        self.assertNotIn("bad", graph.nodes)
        self.assertTrue(any(name == "replan_rejected" for name, _ in events))

    def test_resume_does_not_replay_completed_node_side_effect(self):
        original = TaskGraph([
            GraphNode("done", "已完成副作用", "write"),
            GraphNode("pending", "继续处理", "summarize", depends_on=["done"]),
        ])
        original.nodes["done"].status = NodeStatus.DONE
        original.nodes["done"].result = "artifact.docx"
        restored = TaskGraph.from_snapshot(original.snapshot())
        called = []

        def execute(node, upstream, cancel_event):
            called.append(node.id)
            return GraphCallResult(True, payload=upstream.get("done", "continued"))

        result = GraphRuntime(restored, execute).execute()
        self.assertEqual(called, ["pending"])
        self.assertEqual(restored.nodes["done"].result, "artifact.docx")
        self.assertIn("artifact.docx", result.observations)


if __name__ == "__main__":
    unittest.main()
