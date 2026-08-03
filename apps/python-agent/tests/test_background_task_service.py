from __future__ import annotations

import json
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

from internal.services import PaperReproductionService, ResearchReportService, SandboxTaskService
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


class ReproductionWorkspace(FakeWorkspace):
    def __init__(self, infrastructure, path):
        super().__init__(infrastructure)
        self.path = path
        self.source = {
            "file_id": "paper-source",
            "user_id": "alice",
            "kind": "upload",
            "filename": path.name,
            "content_type": "text/markdown",
        }

    def get(self, file_id, *, owner_id):
        if file_id == self.source["file_id"] and owner_id == self.source["user_id"]:
            return dict(self.source)
        return None

    def path_for(self, file_id, *, owner_id):
        return self.path if self.get(file_id, owner_id=owner_id) else None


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


def test_reproduction_service_completes_readiness_audit_without_auto_execution(tmp_path, monkeypatch):
    paper = tmp_path / "paper.md"
    paper.write_text(
        "Paper without code repository. Accuracy 0.9. " + ("method details " * 30),
        encoding="utf-8",
    )
    infrastructure = FakeInfrastructure("paper_reproduction")
    workspace = ReproductionWorkspace(infrastructure, paper)
    service = PaperReproductionService(
        SimpleNamespace(sandbox_backend="mock", sandbox_timeout_s=10),
        infrastructure,
        workspace,
        FakeQueue(),
    )
    monkeypatch.setattr(
        "internal.services.background_task_service.exec_command_sandbox",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not execute")),
    )

    status = service.run_queued({
        "run_id": "reproduction-1",
        "user_id": "alice",
        "lease_owner": "lease-1",
        "payload": {
            "source_file_id": "paper-source",
            "commands": ['python -c "print(1)"'],
            "confirm_execution": True,
        },
        "lease_lost_event": threading.Event(),
    })

    assert status == "completed"
    assert len(workspace.published) == 2
    result = infrastructure.results[0][2]
    assert result["readiness"] == "blocked"
    assert result["executed"] is False
    assert result["execution_success"] is False


def test_reproduction_service_executes_only_confirmed_user_command_and_compares_metrics(tmp_path, monkeypatch):
    paper = tmp_path / "paper.md"
    paper.write_text(
        "Paper code https://github.com/example/repo reports Accuracy 0.9. "
        + ("method details " * 30),
        encoding="utf-8",
    )
    infrastructure = FakeInfrastructure("paper_reproduction")
    workspace = ReproductionWorkspace(infrastructure, paper)
    service = PaperReproductionService(
        SimpleNamespace(sandbox_backend="mock", sandbox_timeout_s=10),
        infrastructure,
        workspace,
        FakeQueue(),
    )
    calls = []

    def fake_exec(payload, sandbox_cfg, **_kwargs):
        calls.append(dict(payload))
        assert sandbox_cfg.sandbox_network_disabled is True
        assert sandbox_cfg.sandbox_read_only_rootfs is True
        assert sandbox_cfg.sandbox_allow_unsafe_local is False
        return SimpleNamespace(
            command=payload["command"],
            stdout='{"accuracy": 0.91}',
            stderr="",
            exit_code=0,
            duration_ms=12,
            killed=False,
            backend="docker",
            validation=SimpleNamespace(level="safe", reason=""),
        )

    monkeypatch.setattr("internal.services.background_task_service.exec_command_sandbox", fake_exec)
    command = 'python -c "print({\\"accuracy\\": 0.91})"'
    status = service.run_queued({
        "run_id": "reproduction-2",
        "user_id": "alice",
        "lease_owner": "lease-1",
        "payload": {
            "source_file_id": "paper-source",
            "commands": [command],
            "expected_metrics": {"accuracy": 0.9},
            "confirm_execution": True,
            "tolerance": 0.02,
        },
        "lease_lost_event": threading.Event(),
    })

    assert status == "completed"
    assert calls == [{"command": command, "confirm": True, "timeout_s": 10}]
    result = infrastructure.results[0][2]
    assert result["readiness"] == "ready"
    assert result["execution_success"] is True
    assert result["comparison"]["passed"] is True


def test_reproduction_submit_requires_owner_scoped_upload(tmp_path):
    paper = tmp_path / "paper.md"
    paper.write_text("content", encoding="utf-8")
    infrastructure = FakeInfrastructure("paper_reproduction")
    service = PaperReproductionService(
        SimpleNamespace(),
        infrastructure,
        ReproductionWorkspace(infrastructure, paper),
        FakeQueue(),
    )

    try:
        service.submit("paper-source", "bob")
    except ValueError as exc:
        assert "当前用户" in str(exc)
    else:
        raise AssertionError("cross-owner source must be rejected")


def test_reproduction_submit_keeps_chat_readiness_payload_command_free(tmp_path):
    paper = tmp_path / "paper.md"
    paper.write_text("content", encoding="utf-8")
    infrastructure = FakeInfrastructure("paper_reproduction")
    queue = FakeQueue()
    service = PaperReproductionService(
        SimpleNamespace(),
        infrastructure,
        ReproductionWorkspace(infrastructure, paper),
        queue,
    )

    service.submit("paper-source", "alice")

    payload = queue.items[0][2]
    assert payload["commands"] == []
    assert payload["confirm_execution"] is False


def test_reproduction_submit_rejects_oversized_commands_before_queueing(tmp_path):
    paper = tmp_path / "paper.md"
    paper.write_text("content", encoding="utf-8")
    infrastructure = FakeInfrastructure("paper_reproduction")
    queue = FakeQueue()
    service = PaperReproductionService(
        SimpleNamespace(),
        infrastructure,
        ReproductionWorkspace(infrastructure, paper),
        queue,
    )

    service.submit("paper-source", "alice", commands=["x" * 500])
    assert len(queue.items) == 1

    try:
        service.submit("paper-source", "alice", commands=["x" * 501])
    except ValueError as exc:
        assert "500" in str(exc)
    else:
        raise AssertionError("oversized command must be rejected before enqueue")
    assert len(queue.items) == 1


def test_reproduction_plan_records_the_effective_sandbox_policy(tmp_path, monkeypatch):
    paper = tmp_path / "paper.md"
    paper.write_text(
        "Paper code https://github.com/example/repo reports Accuracy 0.9. "
        + ("method details " * 30),
        encoding="utf-8",
    )
    infrastructure = FakeInfrastructure("paper_reproduction")
    workspace = ReproductionWorkspace(infrastructure, paper)
    service = PaperReproductionService(
        SimpleNamespace(
            sandbox_backend="mock",
            sandbox_timeout_s=17,
            sandbox_max_output=2345,
            sandbox_memory_mb=192,
            sandbox_cpu_percent=25,
            sandbox_max_pids=12,
        ),
        infrastructure,
        workspace,
        FakeQueue(),
    )
    calls = []

    def fake_exec(payload, _sandbox_cfg, **kwargs):
        calls.append((dict(payload), dict(kwargs)))
        return SimpleNamespace(
            command=payload["command"], stdout='{"accuracy": 0.9}', stderr="",
            exit_code=0, duration_ms=1, killed=False, backend="mock",
            validation=SimpleNamespace(level="safe", reason=""),
        )

    monkeypatch.setattr("internal.services.background_task_service.exec_command_sandbox", fake_exec)
    status = service.run_queued({
        "run_id": "reproduction-policy",
        "user_id": "alice",
        "lease_owner": "lease-1",
        "payload": {
            "source_file_id": "paper-source",
            "commands": ['python -c "print(1)"'],
            "expected_metrics": {"accuracy": 0.9},
            "confirm_execution": True,
        },
        "lease_lost_event": threading.Event(),
    })

    plan_payload = json.loads(workspace.published[0][0].decode("utf-8"))
    policy = plan_payload["plan"]["execution_policy"]
    assert status == "completed"
    assert policy["max_command_chars"] == 500
    assert policy["max_timeout_seconds_per_command"] == 17
    assert policy["max_output_chars"] == 2345
    assert policy["memory_mb"] == 192
    assert policy["cpu_percent"] == 25
    assert policy["max_pids"] == 12
    assert policy["network"] == "disabled"
    assert policy["filesystem"] == "read_only_root"
    assert calls[0][0]["timeout_s"] == policy["max_timeout_seconds_per_command"]
    assert calls[0][1]["max_timeout_s"] == 300


def test_reproduction_service_does_not_execute_unapproved_commands(tmp_path, monkeypatch):
    paper = tmp_path / "paper.md"
    paper.write_text(
        "Paper code https://github.com/example/repo reports Accuracy 0.9. "
        + ("method details " * 30),
        encoding="utf-8",
    )
    infrastructure = FakeInfrastructure("paper_reproduction")
    workspace = ReproductionWorkspace(infrastructure, paper)
    service = PaperReproductionService(
        SimpleNamespace(sandbox_backend="mock", sandbox_timeout_s=10),
        infrastructure,
        workspace,
        FakeQueue(),
    )
    monkeypatch.setattr(
        "internal.services.background_task_service.exec_command_sandbox",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not execute")),
    )

    status = service.run_queued({
        "run_id": "reproduction-unapproved",
        "user_id": "alice",
        "lease_owner": "lease-1",
        "payload": {
            "source_file_id": "paper-source",
            "commands": ['python -c "print(1)"'],
            "confirm_execution": False,
        },
        "lease_lost_event": threading.Event(),
    })

    assert status == "completed"
    assert infrastructure.results[0][2]["readiness"] == "approval_required"
    assert infrastructure.results[0][2]["executed"] is False


def test_reproduction_cancel_is_owner_scoped(tmp_path):
    paper = tmp_path / "paper.md"
    paper.write_text("content", encoding="utf-8")
    infrastructure = FakeInfrastructure("paper_reproduction")
    infrastructure.run = {
        "run_id": "reproduction-1",
        "user_id": "alice",
        "kind": "paper_reproduction",
        "status": "queued",
    }
    queue = FakeQueue()
    service = PaperReproductionService(
        SimpleNamespace(),
        infrastructure,
        ReproductionWorkspace(infrastructure, paper),
        queue,
    )

    try:
        service.cancel("reproduction-1", "bob")
    except KeyError:
        pass
    else:
        raise AssertionError("cross-owner cancellation must fail")
    service.cancel("reproduction-1", "alice")
    assert queue.cancelled == [("reproduction-1", "alice")]
