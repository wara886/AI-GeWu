from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, TimeoutError, wait
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Optional


class GraphValidationError(ValueError):
    pass


class NodeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


@dataclass
class GraphNode:
    id: str
    name: str
    executor: str
    params: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    race_group: str = ""
    status: NodeStatus = NodeStatus.PENDING
    result: str = ""
    error: str = ""
    retry_count: int = 0

    def snapshot(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "executor": self.executor,
            "params": dict(self.params),
            "depends_on": list(self.depends_on),
            "race_group": self.race_group,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "retry_count": self.retry_count,
        }


class TaskGraph:
    """Mutable DAG with deterministic Kahn-level scheduling."""

    def __init__(self, nodes: Iterable[GraphNode]):
        self.nodes: Dict[str, GraphNode] = {}
        for node in nodes:
            if not node.id:
                raise GraphValidationError("node id cannot be empty")
            if node.id in self.nodes:
                raise GraphValidationError(f"duplicate node id: {node.id}")
            self.nodes[node.id] = node
        self._lock = threading.RLock()
        self.validate()

    @classmethod
    def from_snapshot(cls, snapshot: Dict[str, Any]) -> "TaskGraph":
        nodes = []
        for item in snapshot.get("nodes") or []:
            node_id = str(item.get("id") or "")
            if node_id in {"start", "end"}:
                continue
            try:
                status = NodeStatus(str(item.get("status") or NodeStatus.PENDING.value))
            except ValueError:
                status = NodeStatus.PENDING
            nodes.append(GraphNode(
                id=node_id,
                name=str(item.get("name") or item.get("label") or node_id),
                executor=str(item.get("executor") or item.get("tool") or ""),
                params=dict(item.get("params") or {}),
                depends_on=[str(dep) for dep in item.get("depends_on") or []],
                race_group=str(item.get("race_group") or ""),
                status=status,
                result=str(item.get("result") or ""),
                error=str(item.get("error") or ""),
                retry_count=int(item.get("retry_count") or 0),
            ))
        return cls(nodes)

    def validate(self) -> None:
        with self._lock:
            for node in self.nodes.values():
                for dep in node.depends_on:
                    if dep not in self.nodes:
                        raise GraphValidationError(f"node {node.id} depends on missing node {dep}")
                    if dep == node.id:
                        raise GraphValidationError(f"node {node.id} cannot depend on itself")
            self.topological_levels(include_terminal=True)

    def topological_levels(self, *, include_terminal: bool = True) -> List[List[str]]:
        with self._lock:
            selected = {
                node_id: node
                for node_id, node in self.nodes.items()
                if include_terminal or node.status == NodeStatus.PENDING
            }
            in_degree = {node_id: 0 for node_id in selected}
            children: Dict[str, List[str]] = {node_id: [] for node_id in selected}
            for node_id, node in selected.items():
                for dep in node.depends_on:
                    if dep in selected:
                        in_degree[node_id] += 1
                        children[dep].append(node_id)
            levels: List[List[str]] = []
            processed = 0
            ready = sorted(node_id for node_id, degree in in_degree.items() if degree == 0)
            while ready:
                level = ready
                levels.append(level)
                processed += len(level)
                next_ready: List[str] = []
                for node_id in level:
                    for child in children[node_id]:
                        in_degree[child] -= 1
                        if in_degree[child] == 0:
                            next_ready.append(child)
                ready = sorted(next_ready)
            if processed != len(selected):
                raise GraphValidationError(
                    f"task graph contains a cycle: processed {processed}/{len(selected)} nodes"
                )
            return levels

    def ready_nodes(self) -> List[GraphNode]:
        with self._lock:
            terminal = {NodeStatus.DONE, NodeStatus.FAILED, NodeStatus.SKIPPED, NodeStatus.CANCELLED}
            return [
                self.nodes[node_id]
                for node_id in sorted(self.nodes)
                if self.nodes[node_id].status == NodeStatus.PENDING
                and all(self.nodes[dep].status in terminal for dep in self.nodes[node_id].depends_on)
            ]

    def add_nodes(self, nodes: Iterable[GraphNode]) -> List[str]:
        with self._lock:
            additions = list(nodes)
            if any(node.id in self.nodes for node in additions):
                collisions = sorted(node.id for node in additions if node.id in self.nodes)
                raise GraphValidationError(f"duplicate appended node ids: {', '.join(collisions)}")
            for node in additions:
                self.nodes[node.id] = node
            try:
                self.validate()
            except Exception:
                for node in additions:
                    self.nodes.pop(node.id, None)
                raise
            return [node.id for node in additions]

    def upstream_results(self, node: GraphNode) -> Dict[str, str]:
        with self._lock:
            return {
                dep: self.nodes[dep].result
                for dep in node.depends_on
                if self.nodes[dep].status == NodeStatus.DONE
            }

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "nodes": [self.nodes[node_id].snapshot() for node_id in sorted(self.nodes)],
                "edges": [
                    {"from": dep, "to": node.id}
                    for node in sorted(self.nodes.values(), key=lambda item: item.id)
                    for dep in node.depends_on
                ],
            }


@dataclass
class GraphCallResult:
    success: bool
    payload: str = ""
    error: str = ""
    retryable: bool = False


@dataclass
class GraphRuntimeConfig:
    max_parallel: int = 2
    race_timeout_ms: int = 30_000
    step_timeout_ms: int = 30_000
    max_attempts: int = 3
    retry_delay_ms: int = 200
    replan_enabled: bool = False
    replan_on_failed: bool = True
    replan_after_layer: bool = False
    max_replan: int = 2


@dataclass
class GraphExecutionResult:
    completed: bool
    interrupted: bool
    observations: List[str]
    graph: Dict[str, Any]
    errors: Dict[str, str]


ExecutorFn = Callable[[GraphNode, Dict[str, str], threading.Event], GraphCallResult]
EventFn = Callable[[str, Dict[str, Any]], None]
SnapshotFn = Callable[[Dict[str, Any]], None]
ReplanFn = Callable[[str, TaskGraph, Optional[GraphNode]], Iterable[GraphNode]]


class _CancellationScope:
    """Event-compatible cancellation scope linked to parent scopes."""

    def __init__(self, *parents: Optional[threading.Event]):
        self._local = threading.Event()
        self._parents = tuple(parent for parent in parents if parent is not None)

    def set(self) -> None:
        self._local.set()

    def is_set(self) -> bool:
        return self._local.is_set() or any(parent.is_set() for parent in self._parents)

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self.is_set():
            return True
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while not self.is_set():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            self._local.wait(0.01 if remaining is None else min(0.01, remaining))
        return True


class GraphRuntime:
    """Execute ready DAG layers with bounded parallelism and race groups."""

    def __init__(
        self,
        graph: TaskGraph,
        executor: ExecutorFn,
        *,
        config: Optional[GraphRuntimeConfig] = None,
        cancel_event: Optional[threading.Event] = None,
        on_event: Optional[EventFn] = None,
        on_snapshot: Optional[SnapshotFn] = None,
        replanner: Optional[ReplanFn] = None,
    ):
        self.graph = graph
        self.executor = executor
        self.config = config or GraphRuntimeConfig()
        self.config.max_parallel = max(1, int(self.config.max_parallel or 1))
        self.cancel_event = cancel_event or threading.Event()
        self.on_event = on_event
        self.on_snapshot = on_snapshot
        self.replanner = replanner
        self._semaphore = threading.BoundedSemaphore(self.config.max_parallel)
        self._state_lock = threading.RLock()
        self._forced_skips: set[str] = set()
        self._replan_used = 0

    def execute(self) -> GraphExecutionResult:
        self.graph.validate()
        self._emit("graph_ready", self.graph.snapshot())
        while True:
            if self.cancel_event.is_set():
                self._cancel_pending()
                return self._result(interrupted=True)
            ready = self.graph.ready_nodes()
            if not ready:
                break
            groups: Dict[str, List[GraphNode]] = {}
            singles: List[GraphNode] = []
            for node in ready:
                if node.race_group:
                    groups.setdefault(node.race_group, []).append(node)
                else:
                    singles.append(node)
            workers = min(self.config.max_parallel, max(1, len(singles) + len(groups)))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="task-graph") as pool:
                futures: List[Future[Any]] = [pool.submit(self._execute_node, node) for node in singles]
                futures.extend(pool.submit(self._execute_race, name, nodes) for name, nodes in sorted(groups.items()))
                for future in futures:
                    future.result()
            self._emit("graph_layer_done", self.graph.snapshot())
            self._save_snapshot()
            if self.config.replan_after_layer:
                self._try_replan("layer_done", None)
        return self._result(interrupted=False)

    def _execute_node(
        self,
        node: GraphNode,
        execution_cancel: Optional[threading.Event] = None,
    ) -> GraphCallResult:
        if self.cancel_event.is_set():
            with self._state_lock:
                node.status = NodeStatus.CANCELLED
            return GraphCallResult(False, error="cancelled")
        with self._semaphore:
            with self._state_lock:
                node.status = NodeStatus.RUNNING
            self._emit("node_start", {"id": node.id, "executor": node.executor})
            result = GraphCallResult(False, error="execution failed")
            attempts = max(1, int(self.config.max_attempts or 1))
            for attempt in range(attempts):
                if self.cancel_event.is_set() or (execution_cancel and execution_cancel.is_set()):
                    result = GraphCallResult(False, error="cancelled", retryable=False)
                    break
                result = self._run_attempt(node, execution_cancel)
                if result.success or not result.retryable:
                    break
                node.retry_count = attempt + 1
                self._emit(
                    "node_retry",
                    {
                        "id": node.id,
                        "executor": node.executor,
                        "retry_count": node.retry_count,
                        "error": result.error,
                    },
                )
                if attempt < attempts - 1 and self.config.retry_delay_ms > 0:
                    time.sleep(self.config.retry_delay_ms / 1000.0)
            with self._state_lock:
                if node.id in self._forced_skips:
                    node.status = NodeStatus.SKIPPED
                    node.result = ""
                    node.error = "race loser"
                elif result.success:
                    node.status = NodeStatus.DONE
                    node.result = str(result.payload or "")
                    node.error = ""
                    self._emit("node_done", {"id": node.id, "executor": node.executor})
                else:
                    was_cancelled = self.cancel_event.is_set() or bool(execution_cancel and execution_cancel.is_set())
                    node.status = NodeStatus.CANCELLED if was_cancelled else NodeStatus.FAILED
                    node.error = str(result.error or "execution failed")
                    self._emit("node_failed", {"id": node.id, "executor": node.executor, "error": node.error})
                    if not was_cancelled and self.config.replan_on_failed:
                        self._try_replan("node_failed", node)
            return result

    def _run_attempt(
        self,
        node: GraphNode,
        execution_cancel: Optional[threading.Event],
    ) -> GraphCallResult:
        attempt_cancel = _CancellationScope(self.cancel_event, execution_cancel)

        def invoke() -> GraphCallResult:
            try:
                return self.executor(node, self.graph.upstream_results(node), attempt_cancel)
            except Exception as exc:
                return GraphCallResult(False, error=str(exc), retryable=False)

        timeout_s = max(0, int(self.config.step_timeout_ms or 0)) / 1000.0
        if timeout_s <= 0:
            return invoke()
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"node-{node.id}")
        future = pool.submit(invoke)
        try:
            return future.result(timeout=timeout_s)
        except TimeoutError:
            attempt_cancel.set()
            future.cancel()
            return GraphCallResult(
                False,
                error=f"node {node.id} timed out after {int(self.config.step_timeout_ms)} ms",
                # A timed-out thread may already have committed an external
                # effect, so it is settled and never retried automatically.
                retryable=False,
            )
        finally:
            # Python cannot safely kill a running thread. Waiting prevents a
            # late state mutation or duplicate side effect after this returns.
            pool.shutdown(wait=True, cancel_futures=True)

    def _execute_race(self, race_group: str, nodes: List[GraphNode]) -> None:
        local_cancel = threading.Event()

        def run(node: GraphNode) -> GraphCallResult:
            if local_cancel.is_set():
                node.status = NodeStatus.SKIPPED
                return GraphCallResult(False, error="race skipped")
            return self._execute_node(node, local_cancel)

        pool = ThreadPoolExecutor(max_workers=len(nodes), thread_name_prefix=f"race-{race_group}")
        pending = {pool.submit(run, node): node for node in nodes}
        deadline = time.monotonic() + max(0, self.config.race_timeout_ms) / 1000.0
        winner: Optional[GraphNode] = None
        timed_out = False
        try:
            while pending and winner is None:
                timeout = None if self.config.race_timeout_ms <= 0 else max(0.0, deadline - time.monotonic())
                if timeout == 0:
                    timed_out = True
                    break
                done, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                if not done:
                    timed_out = True
                    break
                for future in done:
                    node = pending.pop(future)
                    result = future.result()
                    if result.success and winner is None:
                        winner = node
                        with self._state_lock:
                            self._forced_skips.update(item.id for item in nodes if item.id != node.id)
                        local_cancel.set()
                        self._emit("race_won", {"race_group": race_group, "winner": node.id})
                        break
            local_cancel.set()
            for future in pending:
                future.cancel()
        finally:
            # A race result is not published until every worker has settled.
            # Cooperative executors stop immediately; non-cooperative ones may
            # extend latency, but cannot mutate state after the graph returns.
            pool.shutdown(wait=True, cancel_futures=True)

        with self._state_lock:
            if winner is not None:
                for node in nodes:
                    if node.id == winner.id:
                        continue
                    node.status = NodeStatus.SKIPPED
                    node.result = ""
                    node.error = "race loser"
            else:
                for node in nodes:
                    if timed_out or node.status in {NodeStatus.PENDING, NodeStatus.RUNNING, NodeStatus.CANCELLED}:
                        node.result = ""
                        node.error = "race timeout or no successful result"
                    node.status = NodeStatus.FAILED

    def _cancel_pending(self) -> None:
        for node in self.graph.nodes.values():
            if node.status in {NodeStatus.PENDING, NodeStatus.RUNNING}:
                node.status = NodeStatus.CANCELLED

    def _try_replan(self, reason: str, failed_node: Optional[GraphNode]) -> List[str]:
        if (
            not self.config.replan_enabled
            or self.replanner is None
            or self._replan_used >= max(0, int(self.config.max_replan or 0))
        ):
            return []
        self._replan_used += 1
        try:
            additions = list(self.replanner(reason, self.graph, failed_node) or [])
            added = self.graph.add_nodes(additions) if additions else []
        except Exception as exc:
            self._emit("replan_rejected", {"reason": reason, "error": str(exc)})
            return []
        if added:
            self._emit(
                "replan",
                {
                    "reason": reason,
                    "added": added,
                    "used_count": self._replan_used,
                    "max_count": self.config.max_replan,
                },
            )
        return added

    def _save_snapshot(self) -> None:
        if self.on_snapshot:
            self.on_snapshot(
                {
                    "type": "graph_runtime",
                    "replan_used": self._replan_used,
                    "graph": self.graph.snapshot(),
                }
            )

    def _emit(self, event: str, payload: Dict[str, Any]) -> None:
        if self.on_event:
            self.on_event(event, payload)

    def _result(self, *, interrupted: bool) -> GraphExecutionResult:
        nodes = list(self.graph.nodes.values())
        return GraphExecutionResult(
            completed=not interrupted and all(
                node.status in {NodeStatus.DONE, NodeStatus.FAILED, NodeStatus.SKIPPED}
                for node in nodes
            ),
            interrupted=interrupted,
            observations=[node.result for node in nodes if node.status == NodeStatus.DONE and node.result],
            graph=self.graph.snapshot(),
            errors={node.id: node.error for node in nodes if node.error},
        )
