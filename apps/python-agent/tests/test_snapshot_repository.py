from __future__ import annotations

import json

from internal.repositories import InfrastructureSnapshotRepository


class FakeInfrastructure:
    def __init__(self):
        self.saved = []
        self.rows = [
            {"task_id": "a", "state": {"user_id": "alice", "status": "completed"}},
            {"task_id": "b", "state": {"user_id": "bob", "status": "failed"}},
            {"task_id": "legacy", "state": {"status": "completed"}},
        ]

    def save_snapshot(self, task_id, state_json):
        self.saved.append((task_id, state_json))

    def list_snapshots(self, limit=50):
        return self.rows[:limit]

    def get_snapshot(self, task_id):
        return next((row for row in self.rows if row["task_id"] == task_id), None)

    def update_snapshot_intent_shadow(self, task_id, owner_id, query_sha256, hybrid_shadow):
        self.intent_shadow_update = (task_id, owner_id, query_sha256, hybrid_shadow)
        return owner_id == "alice" and query_sha256 == "query-hash"

    def mark_interrupted_hybrid_shadows(self):
        self.recovery_called = True
        return 2


def test_snapshot_repository_delegates_save_without_changing_payload():
    infrastructure = FakeInfrastructure()
    repository = InfrastructureSnapshotRepository(infrastructure)

    state = {"user_id": "alice", "status": "completed"}
    repository.save("task-1", json.dumps(state, ensure_ascii=False))

    assert infrastructure.saved == [("task-1", json.dumps(state, ensure_ascii=False))]


def test_snapshot_repository_scopes_list_and_get_by_owner():
    repository = InfrastructureSnapshotRepository(FakeInfrastructure())

    assert [row["task_id"] for row in repository.list(owner_id="alice")] == ["a"]
    assert repository.get("a", owner_id="alice")["task_id"] == "a"
    assert repository.get("a", owner_id="bob") is None
    assert repository.list(owner_id="default_user")[0]["task_id"] == "legacy"


def test_snapshot_repository_keeps_unscoped_legacy_behavior_for_internal_reads():
    repository = InfrastructureSnapshotRepository(FakeInfrastructure())

    assert [row["task_id"] for row in repository.list()] == ["a", "b", "legacy"]
    assert repository.get("b")["task_id"] == "b"


def test_snapshot_repository_delegates_owner_and_query_guarded_shadow_patch():
    infrastructure = FakeInfrastructure()
    repository = InfrastructureSnapshotRepository(infrastructure)
    result = {"schema_version": "hybrid-intent-shadow-v1", "status": "completed"}

    assert repository.update_intent_shadow("a", "alice", "query-hash", result) is True
    assert infrastructure.intent_shadow_update == ("a", "alice", "query-hash", result)
    assert repository.update_intent_shadow("a", "bob", "query-hash", result) is False


def test_snapshot_repository_delegates_interrupted_shadow_recovery():
    infrastructure = FakeInfrastructure()
    repository = InfrastructureSnapshotRepository(infrastructure)

    assert repository.mark_interrupted_hybrid_shadows() == 2
    assert infrastructure.recovery_called is True
