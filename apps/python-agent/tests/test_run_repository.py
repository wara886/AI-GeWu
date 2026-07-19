from __future__ import annotations

from internal.repositories import InfrastructureRunRepository
from internal.agent.agent import UnifiedAgent
from internal.runtime.runtime import RuntimeState


class FakeInfrastructure:
    def __init__(self):
        self.calls = []

    def shadow_write_run(self, snapshot, owner_id):
        self.calls.append((snapshot, owner_id))

    def begin_shadow_run(self, snapshot, owner_id):
        self.calls.append(("begin", snapshot, owner_id))

    def append_run_event(self, run_id, seq, event):
        self.calls.append(("event", run_id, seq, event))

    def write_run_checkpoint(self, run_id, owner_id, checkpoint):
        self.calls.append(("checkpoint", run_id, owner_id, checkpoint))

    def get_run_checkpoint(self, run_id, owner_id):
        return {"run_id": run_id, "owner_id": owner_id, "checkpoint_version": "graph-runtime-v1"}

    def list_run_events(self, run_id, owner_id, after_seq=0, limit=200):
        return [{"seq": after_seq + 1, "event": "step", "data": {"event": "step"}}]

    def get_run_result(self, run_id, owner_id):
        return {"task_id": run_id, "owner_id": owner_id, "answer": "restored"}

    def last_run_event_seq(self, run_id, owner_id):
        return 7

    def finalize_run_recovery(self, run_id, owner_id, snapshot, checkpoint):
        self.calls.append(("finalize", run_id, owner_id, snapshot, checkpoint))
        return True


def test_run_repository_is_disabled_by_default():
    infrastructure = FakeInfrastructure()
    repository = InfrastructureRunRepository(infrastructure)

    repository.shadow_write({"task_id": "run-1", "status": "completed"}, "alice")

    assert infrastructure.calls == []


def test_run_repository_forwards_owner_and_snapshot_when_enabled():
    infrastructure = FakeInfrastructure()
    repository = InfrastructureRunRepository(infrastructure, enabled=True)
    snapshot = {"task_id": "run-1", "status": "completed", "events": []}

    repository.shadow_write(snapshot, "alice")

    assert infrastructure.calls == [(snapshot, "alice")]


def test_run_repository_streams_incremental_events_only_when_enabled():
    infrastructure = FakeInfrastructure()
    repository = InfrastructureRunRepository(infrastructure, enabled=True)
    snapshot = {"task_id": "run-live", "status": "created"}

    repository.begin(snapshot, "alice")
    repository.append_event("run-live", 1, {"event": "start"})
    events = repository.list_events("run-live", "alice", after_seq=4)

    assert infrastructure.calls == [
        ("begin", snapshot, "alice"),
        ("event", "run-live", 1, {"event": "start"}),
    ]
    assert events[0]["seq"] == 5


def test_run_repository_persists_and_reads_graph_checkpoint_only_when_enabled():
    infrastructure = FakeInfrastructure()
    repository = InfrastructureRunRepository(infrastructure, enabled=True)
    checkpoint = {"checkpoint_version": "graph-runtime-v1", "graph": {"nodes": []}}

    repository.write_checkpoint("run-graph", "alice", checkpoint)
    restored = repository.get_checkpoint("run-graph", "alice")

    assert infrastructure.calls == [("checkpoint", "run-graph", "alice", checkpoint)]
    assert restored == {"run_id": "run-graph", "owner_id": "alice", "checkpoint_version": "graph-runtime-v1"}


def test_runtime_event_sink_receives_monotonic_sequence_numbers():
    from internal.runtime.runtime import RuntimeState

    received = []
    runtime = RuntimeState(task_id="run-seq", query="q", event_sink=lambda seq, event: received.append((seq, event["event"])))
    runtime.start("chat")
    runtime.set_phase("generating")
    runtime.complete()

    assert received == [(1, "start"), (2, "phase"), (3, "complete")]


def test_runtime_cancel_is_terminal_and_idempotent():
    received = []
    runtime = RuntimeState(task_id="run-cancel", query="q", event_sink=lambda seq, event: received.append((seq, event["event"])))
    runtime.start("react")

    runtime.cancel()
    runtime.cancel()

    assert runtime.snapshot()["status"] == "cancelled"
    assert runtime.snapshot()["phase"] == "cancelled"
    assert received == [(1, "start"), (2, "cancel")]


def test_run_repository_reads_owner_scoped_final_result():
    repository = InfrastructureRunRepository(FakeInfrastructure(), enabled=True)

    result = repository.get_result("run-result", "alice")

    assert result == {"task_id": "run-result", "owner_id": "alice", "answer": "restored"}


def test_run_repository_forwards_recovery_sequence_and_terminal_state():
    infrastructure = FakeInfrastructure()
    repository = InfrastructureRunRepository(infrastructure, enabled=True)
    snapshot = {"task_id": "run-recovery", "status": "completed"}
    checkpoint = {"checkpoint_version": "graph-runtime-v1", "graph": {"nodes": []}}

    last_seq = repository.last_event_seq("run-recovery", "alice")
    finalized = repository.finalize_recovery(
        "run-recovery",
        "alice",
        snapshot,
        checkpoint,
    )

    assert last_seq == 7
    assert finalized is True
    assert infrastructure.calls == [
        ("finalize", "run-recovery", "alice", snapshot, checkpoint),
    ]


def test_runtime_snapshot_writes_legacy_repository_before_shadow_repository():
    calls = []

    class LegacyRepository:
        def save(self, task_id, state_json):
            calls.append(("legacy", task_id))

    class ShadowRepository:
        def shadow_write(self, snapshot, owner_id):
            calls.append(("shadow", snapshot["task_id"], owner_id))

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent._request_local = None
    agent._default_user_id = "alice"
    agent.inf = type("Infrastructure", (), {"save_snapshot": lambda *_args: None})()
    agent.snapshot_repository = LegacyRepository()
    agent.run_repository = ShadowRepository()
    runtime = RuntimeState(task_id="run-order", query="q")
    runtime.start("chat")
    runtime.complete()

    agent._save_runtime_snapshot(runtime)

    assert calls == [("legacy", "run-order"), ("shadow", "run-order", "alice")]
