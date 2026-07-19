from __future__ import annotations

import threading
import time

import pytest

from internal.runtime import GraphExecutionResult
from internal.services import (
    ReadOnlyRecoveryService,
    RecoveryCheckpointNotFound,
    RecoveryLeaseActive,
)


class FakeRepository:
    def __init__(self):
        self.checkpoint = {
            "checkpoint_version": "graph-runtime-v1",
            "executor_version": "agent-tools-v1:test",
            "graph": {"nodes": []},
        }
        self.result = {"_pending": True, "status": "running"}
        self.events = []
        self.checkpoints = []
        self.finalized = []
        self.operations = []
        self.claimed = True
        self.released = []

    def get_result(self, task_id, owner_id):
        return self.result

    def get_checkpoint(self, task_id, owner_id):
        return self.checkpoint

    def last_event_seq(self, task_id, owner_id):
        return 4

    def append_event(self, task_id, seq, event):
        self.events.append((task_id, seq, event))
        self.operations.append(("event", event["event"]))

    def write_checkpoint(self, task_id, owner_id, checkpoint):
        self.checkpoint = checkpoint
        self.checkpoints.append((task_id, owner_id, checkpoint))

    def finalize_recovery(
        self, task_id, owner_id, snapshot, checkpoint, terminal_seq, terminal_event,
    ):
        self.finalized.append((task_id, owner_id, snapshot, checkpoint))
        self.operations.append(("finalize", snapshot["status"]))
        self.events.append((task_id, terminal_seq, terminal_event))
        self.operations.append(("event", terminal_event["event"]))
        self.result = snapshot["response"]
        return True

    def claim_recovery(self, task_id, owner_id, on_lease_lost=None):
        return self.claimed

    def release_recovery(self, task_id, owner_id):
        self.released.append((task_id, owner_id))


class FakeAgent:
    def __init__(self, result, delay=0):
        self.result = result
        self.delay = delay
        self.calls = 0

    def resume_read_only_checkpoint(
        self, checkpoint, owner_id, *, on_event, on_checkpoint, cancel_event,
    ):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        on_event("graph_ready", self.result.graph)
        on_checkpoint({
            **checkpoint,
            "graph": self.result.graph,
        })
        return self.result


def _execution(*, errors=None):
    graph = {
        "nodes": [{
            "id": "rag",
            "executor": "rag_search",
            "params": {"query": "Docker"},
            "status": "failed" if errors else "done",
            "attempt_count": 1,
        }],
        "edges": [],
    }
    return GraphExecutionResult(
        completed=True,
        interrupted=False,
        observations=[] if errors else ["Docker evidence"],
        graph=graph,
        errors=dict(errors or {}),
    )


def test_recovery_service_persists_monotonic_events_checkpoint_and_result():
    repository = FakeRepository()
    agent = FakeAgent(_execution())
    service = ReadOnlyRecoveryService(agent, repository)

    result = service.resume("task-1", "alice")

    assert result["success"] is True
    assert result["answer"] == "Docker evidence"
    assert result["mode"] == "rag"
    assert [item[1] for item in repository.events] == [5, 6, 7]
    assert [item[2]["event"] for item in repository.events] == ["phase", "graph_ready", "complete"]
    assert repository.checkpoints[-1][2]["graph"]["nodes"][0]["status"] == "done"
    assert repository.finalized[-1][2]["response"] == result
    assert repository.operations[-2:] == [("finalize", "completed"), ("event", "complete")]


def test_recovery_service_persists_failed_graph_as_unsuccessful_result():
    repository = FakeRepository()
    service = ReadOnlyRecoveryService(FakeAgent(_execution(errors={"rag": "timeout"})), repository)

    result = service.resume("task-failed", "alice")

    assert result["success"] is False
    assert result["status"] == "failed"
    assert "timeout" in result["answer"]
    assert repository.events[-1][2]["event"] == "fail"
    assert repository.finalized[-1][2]["status"] == "failed"


def test_recovery_service_serializes_duplicate_requests_and_reuses_final_result():
    repository = FakeRepository()
    agent = FakeAgent(_execution(), delay=0.05)
    service = ReadOnlyRecoveryService(agent, repository)
    results = []

    threads = [
        threading.Thread(target=lambda: results.append(service.resume("task-race", "alice")))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert agent.calls == 1
    assert len(results) == 2
    assert results[0] == results[1]
    assert [item[2]["event"] for item in repository.events].count("complete") == 1


def test_recovery_service_rejects_missing_owner_scoped_checkpoint():
    repository = FakeRepository()
    repository.result = None
    repository.checkpoint = None
    service = ReadOnlyRecoveryService(FakeAgent(_execution()), repository)

    with pytest.raises(RecoveryCheckpointNotFound, match="checkpoint"):
        service.resume("missing", "foreign")


def test_recovery_service_rejects_active_lease_without_running_agent():
    repository = FakeRepository()
    repository.claimed = False
    service = ReadOnlyRecoveryService(FakeAgent(_execution()), repository)

    with pytest.raises(RecoveryLeaseActive, match="有效租约"):
        service.resume("active", "alice")


def test_recovery_service_releases_claim_when_execution_raises():
    repository = FakeRepository()

    class FailingAgent:
        def resume_read_only_checkpoint(self, *_args, **_kwargs):
            raise RuntimeError("crashed")

    service = ReadOnlyRecoveryService(FailingAgent(), repository)

    with pytest.raises(RuntimeError, match="crashed"):
        service.resume("task-crashed", "alice")

    assert repository.released == [("task-crashed", "alice")]
