from __future__ import annotations

import json

from internal.agent.agent import Response, UnifiedAgent
from internal.repositories import InfrastructureRunRepository, InfrastructureSnapshotRepository
from internal.runtime.runtime import RuntimeState
from internal.security.persistence import (
    sanitize_persisted_json,
    sanitize_persisted_text,
    sanitize_persisted_value,
)


def test_persistence_sanitizer_removes_unsafe_controls_but_preserves_layout():
    value = "before\x00after\x01\nline\r\nnext\tcell\x7f"

    assert sanitize_persisted_text(value) == "beforeafter\nline\r\nnext\tcell"


def test_persistence_sanitizer_handles_nested_json_and_redacts_secrets():
    payload = {
        "query": "hello\x00world",
        "events": [{"output": "api_key=secret-value\x02"}],
        "tuple": ("safe\tvalue", "bad\x0bvalue"),
    }

    cleaned = sanitize_persisted_value(payload)
    serialized = sanitize_persisted_json(json.dumps(payload))

    assert cleaned["query"] == "helloworld"
    assert cleaned["events"][0]["output"] == "api_key=***"
    assert cleaned["tuple"] == ("safe\tvalue", "badvalue")
    assert "\u0000" not in serialized
    assert json.loads(serialized)["query"] == "helloworld"


def test_snapshot_and_run_repositories_sanitize_at_the_boundary():
    calls = []

    class Infrastructure:
        def save_snapshot(self, task_id, state_json):
            calls.append(("snapshot", task_id, json.loads(state_json)))
            return True

        def append_run_event(self, run_id, seq, event, lease_owner, lease_seconds):
            calls.append(("event", run_id, seq, event))

    infrastructure = Infrastructure()
    snapshot_repository = InfrastructureSnapshotRepository(infrastructure)
    run_repository = InfrastructureRunRepository(
        infrastructure,
        enabled=True,
        worker_id="worker-test",
    )

    assert snapshot_repository.save("task-1", '{"nested":{"value":"a\\u0000b"}}') is True
    run_repository.append_event("task-1", 1, {"event": "step", "value": "c\x00d"})

    assert calls[0][2]["nested"]["value"] == "ab"
    assert calls[1][3]["value"] == "cd"


def test_runtime_snapshot_failure_is_visible_in_response_task():
    class FailedSnapshotRepository:
        def save(self, _task_id, _state_json):
            return False

    class DisabledRunRepository:
        def shadow_write(self, _snapshot, _owner_id):
            return None

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent._request_local = None
    agent._default_user_id = "alice"
    agent.inf = type("Infrastructure", (), {"save_snapshot": lambda *_args: False})()
    agent.snapshot_repository = FailedSnapshotRepository()
    agent.run_repository = DisabledRunRepository()
    runtime = RuntimeState(task_id="task-failed-persist", query="hello\x00world")
    runtime.start("chat")
    runtime.complete()
    response = Response(query="hello", task=runtime.snapshot())

    agent._save_runtime_snapshot(runtime, response)

    assert response.task["persistence"] == {
        "snapshot": "failed",
        "recoverable": False,
        "message": "任务结果已返回，但恢复快照保存失败。",
    }
