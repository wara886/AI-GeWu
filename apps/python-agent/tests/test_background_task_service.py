from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

from internal.services import ResearchReportService, SandboxTaskService
from internal.sandbox import exec_command_sandbox


class FakeQueue:
    def __init__(self):
        self.items = []
        self.cancelled = []

    def enqueue(self, run_id, owner, payload):
        self.items.append((run_id, owner, payload))

    def cancel(self, run_id, owner):
        self.cancelled.append((run_id, owner))
        return True


class FakeInfrastructure:
    def __init__(self, kind):
        self.kind = kind
        self.owned = True
        self.events = []
        self.results = []
        self.run = None

    def get_background_run(self, run_id, owner, kind):
        if self.run and (run_id, owner, kind) == (self.run["run_id"], self.run["user_id"], self.kind):
            return dict(self.run)
        return None

    def owns_background_run(self, _run_id, _kind, _lease_owner):
        return self.owned

    def append_background_run_event(self, run_id, kind, event, payload, lease_owner=""):
        if lease_owner and not self.owned:
            return False
        self.events.append((run_id, kind, event, payload, lease_owner))
        return True

    def list_background_run_events(self, _run_id, after_seq=0):
        return [{"seq": i, "event": row[2], "payload": row[3]} for i, row in enumerate(self.events, 1) if i > after_seq]

    def set_background_run_result(self, run_id, kind, result, lease_owner=""):
        if not self.owned:
            return False
        self.results.append((run_id, kind, result, lease_owner))
        return True


class FakeWorkspace:
    def __init__(self, infrastructure):
        self.infrastructure = infrastructure
        self.published = []

    def stage_for_run(self, content, **kwargs):
        if not self.infrastructure.owned:
            return None
        row = {"file_id": "artifact-1", "filename": kwargs["filename"]}
        self.published.append((content, kwargs))
        return row


class FakeAgent:
    def __init__(self, infrastructure):
        self.infrastructure = infrastructure
        self._request_local = SimpleNamespace()

    def request_lock(self, _owner):
        return nullcontext()

    def _ensure_user_context(self, _owner):
        return None

    def _activate_light_request_context(self, _owner):
        return None

    def _run_subagents(self, query, _run_id):
        step = SimpleNamespace(type=SimpleNamespace(value="observation"), content=f"证据：{query}")
        return "统一结论", [step]


def test_research_report_publishes_one_lease_guarded_artifact():
    infrastructure = FakeInfrastructure("research_report")
    workspace = FakeWorkspace(infrastructure)
    service = ResearchReportService(FakeAgent(infrastructure), infrastructure, workspace, FakeQueue())
    status = service.run_queued({
        "run_id": "research-1", "user_id": "alice", "lease_owner": "lease-1",
        "payload": {"query": "Agent 可靠性"}, "lease_lost_event": threading.Event(),
    })
    assert status == "completed"
    assert len(workspace.published) == 1
    assert len(infrastructure.results) == 1
    assert infrastructure.results[0][2]["artifact_id"] == "artifact-1"


def test_research_report_does_not_publish_after_lease_loss():
    infrastructure = FakeInfrastructure("research_report")
    workspace = FakeWorkspace(infrastructure)
    agent = FakeAgent(infrastructure)

    def lose_lease(query, run_id):
        infrastructure.owned = False
        return FakeAgent._run_subagents(agent, query, run_id)

    agent._run_subagents = lose_lease
    service = ResearchReportService(agent, infrastructure, workspace, FakeQueue())
    status = service.run_queued({
        "run_id": "research-1", "user_id": "alice", "lease_owner": "lease-1",
        "payload": {"query": "Agent 可靠性"}, "lease_lost_event": threading.Event(),
    })
    assert status == "interrupted"
    assert workspace.published == []
    assert infrastructure.results == []


def test_background_task_status_is_owner_scoped():
    infrastructure = FakeInfrastructure("research_report")
    infrastructure.run = {
        "run_id": "research-1", "user_id": "alice", "kind": "research_report", "status": "queued",
    }
    service = ResearchReportService(FakeAgent(infrastructure), infrastructure, FakeWorkspace(infrastructure), FakeQueue())
    assert service.status("research-1", "alice")["status"] == "queued"
    try:
        service.status("research-1", "bob")
    except KeyError:
        pass
    else:
        raise AssertionError("cross-owner task access must fail")


def test_research_retry_submission_creates_new_task_id():
    infrastructure = FakeInfrastructure("research_report")
    queue = FakeQueue()
    service = ResearchReportService(FakeAgent(infrastructure), infrastructure, FakeWorkspace(infrastructure), queue)
    first = service.submit("可靠性研究", "alice")
    second = service.submit("可靠性研究", "alice")
    assert first["task_id"] != second["task_id"]
    assert len(queue.items) == 2


def test_sandbox_task_persists_structured_result_with_mock_backend():
    infrastructure = FakeInfrastructure("sandbox_exec")
    workspace = FakeWorkspace(infrastructure)
    cfg = SimpleNamespace(
        sandbox_backend="mock", sandbox_timeout_s=10, sandbox_max_output=4000,
        sandbox_memory_mb=128, sandbox_cpu_percent=50, sandbox_max_pids=64,
        sandbox_network_disabled=True, sandbox_read_only_rootfs=True,
    )
    service = SandboxTaskService(cfg, infrastructure, workspace, FakeQueue())
    status = service.run_queued({
        "run_id": "sandbox-1", "user_id": "alice", "lease_owner": "lease-1",
        "payload": {"command": "python -V", "timeout_s": 60},
        "lease_lost_event": threading.Event(),
    })
    assert status == "completed"
    assert len(workspace.published) == 1
    assert infrastructure.results[0][2]["backend"] == "mock"


def test_local_sandbox_process_stops_when_cancelled():
    cancel = threading.Event()
    timer = threading.Timer(0.15, cancel.set)
    timer.start()
    started = time.monotonic()
    try:
        result = exec_command_sandbox(
            {"command": "python -c \"__import__('time').sleep(5)\"", "timeout_s": 5},
            SimpleNamespace(
                sandbox_backend="local",
                sandbox_allow_unsafe_local=True,
                sandbox_timeout_s=5,
                sandbox_max_output=1000,
            ),
            cancel_event=cancel,
            max_timeout_s=10,
        )
    finally:
        timer.cancel()
    assert result.killed is True
    assert result.exit_code == -9
    assert time.monotonic() - started < 2
