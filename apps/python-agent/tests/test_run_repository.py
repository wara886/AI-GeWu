from __future__ import annotations

from internal.repositories import InfrastructureRunRepository
from internal.agent.agent import UnifiedAgent
from internal.runtime.runtime import RuntimeState


class FakeInfrastructure:
    def __init__(self):
        self.calls = []

    def shadow_write_run(self, snapshot, owner_id):
        self.calls.append((snapshot, owner_id))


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
