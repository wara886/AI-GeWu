from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

from internal.services import DOCUMENT_INGEST_KIND, DocumentIngestService


class FakeWorkspace:
    def __init__(self, path: Path):
        self.path = path
        self.row = {
            "file_id": "wf-1", "user_id": "alice", "filename": "guide.md",
            "status": "staged", "metadata": {},
        }
        self.marks = []

    def get(self, file_id, *, owner_id):
        return dict(self.row) if file_id == "wf-1" and owner_id == "alice" else None

    def path_for(self, file_id, *, owner_id):
        return self.path if self.get(file_id, owner_id=owner_id) else None

    def mark(self, file_id, *, owner_id, status, document_id="", error="", metadata=None):
        if not self.get(file_id, owner_id=owner_id):
            return None
        self.row.update({"status": status, "error": error})
        if document_id:
            self.row["document_id"] = document_id
        self.row["metadata"] = {**self.row.get("metadata", {}), **(metadata or {})}
        self.marks.append((status, document_id, error, dict(metadata or {})))
        return dict(self.row)


class FakeQueue:
    def __init__(self):
        self.enqueued = []
        self.cancelled = []

    def enqueue(self, run_id, owner_id, payload):
        self.enqueued.append((run_id, owner_id, payload))

    def cancel(self, run_id, owner_id):
        self.cancelled.append((run_id, owner_id))
        return True


class FakeInfrastructure:
    def __init__(self):
        self.owned = True
        self.published = []
        self.discarded = []
        self.already_published = False
        self.run = {
            "run_id": "run-1", "kind": DOCUMENT_INGEST_KIND, "user_id": "alice",
            "payload": {"file_id": "wf-1"}, "status": "running", "attempts": 1,
            "last_error": "",
        }

    def get_background_run(self, run_id, owner_id, kind):
        return dict(self.run) if (run_id, owner_id, kind) == ("run-1", "alice", DOCUMENT_INGEST_KIND) else None

    def owns_background_run(self, run_id, kind, lease_owner):
        return self.owned and (run_id, kind, lease_owner) == ("run-1", DOCUMENT_INGEST_KIND, "lease-1")

    def has_published_rag_document(self, _doc_id, _owner_id):
        return self.already_published

    def publish_staged_rag_document(self, doc_id, owner_id, expected_count, **lease):
        self.published.append((doc_id, owner_id, expected_count, lease))
        return expected_count if self.owned else 0

    def discard_staged_rag_document(self, doc_id, owner_id):
        self.discarded.append((doc_id, owner_id))
        return 1


class FakeAgent:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.rag = SimpleNamespace(
            document_id=lambda _text, _owner: "doc-1",
            _remember_upload_doc=lambda *_args, **_kwargs: None,
            loaded=False,
        )

    def rag_ingest(self, text, **kwargs):
        self.calls.append((text, kwargs))
        if self.fail:
            raise RuntimeError("embedding failed")
        return 2


def service(tmp_path):
    path = tmp_path / "source.source"
    path.write_text("durable document", encoding="utf-8")
    workspace = FakeWorkspace(path)
    infrastructure = FakeInfrastructure()
    queue = FakeQueue()
    agent = FakeAgent()
    return DocumentIngestService(agent, infrastructure, workspace, queue), agent, infrastructure, workspace, queue


def job(cancel_event=None):
    return {
        "run_id": "run-1", "user_id": "alice", "lease_owner": "lease-1",
        "payload": {"file_id": "wf-1"},
        "lease_lost_event": cancel_event or threading.Event(),
    }


def test_document_ingest_submits_durable_file_and_owner(tmp_path):
    runner, _agent, _infrastructure, _workspace, queue = service(tmp_path)

    result = runner.submit("wf-1", "alice")

    assert result["accepted"] is True
    assert queue.enqueued == [(result["task_id"], "alice", {"file_id": "wf-1"})]


def test_document_ingest_publishes_only_with_current_lease(tmp_path):
    runner, agent, infrastructure, workspace, _queue = service(tmp_path)

    status = runner.run_queued(job())

    assert status == "completed"
    assert agent.calls[0][1]["visible"] is False
    assert infrastructure.published == [(
        "doc-1", "alice", 2,
        {"run_id": "run-1", "run_kind": DOCUMENT_INGEST_KIND, "lease_owner": "lease-1"},
    )]
    assert infrastructure.discarded == [("doc-1", "alice")]
    assert workspace.row["status"] == "indexed"
    assert workspace.row["document_id"] == "doc-1"


def test_document_ingest_does_not_publish_after_lease_loss(tmp_path):
    runner, agent, infrastructure, workspace, _queue = service(tmp_path)
    lost = threading.Event()

    def lose_lease(_text, **kwargs):
        agent.calls.append((_text, kwargs))
        lost.set()
        infrastructure.owned = False
        return 2

    agent.rag_ingest = lose_lease
    status = runner.run_queued(job(lost))

    assert status == "interrupted"
    assert infrastructure.published == []
    assert infrastructure.discarded == [("doc-1", "alice")]
    assert workspace.row["status"] == "indexing"


def test_document_ingest_failure_discards_only_while_lease_is_owned(tmp_path):
    runner, agent, infrastructure, workspace, _queue = service(tmp_path)
    agent.fail = True

    status = runner.run_queued(job())

    assert status == "failed"
    assert infrastructure.discarded == [("doc-1", "alice"), ("doc-1", "alice")]
    assert workspace.row["status"] == "failed"
    assert "embedding failed" in workspace.row["error"]


def test_document_ingest_reuses_already_published_document(tmp_path):
    runner, agent, infrastructure, workspace, _queue = service(tmp_path)
    infrastructure.already_published = True

    status = runner.run_queued(job())

    assert status == "completed"
    assert agent.calls == []
    assert infrastructure.published == []
    assert workspace.row["metadata"]["deduplicated"] is True


def test_document_ingest_status_cancel_and_owner_isolation(tmp_path):
    runner, _agent, infrastructure, _workspace, queue = service(tmp_path)

    assert runner.status("run-1", "alice")["status"] == "running"
    assert runner.cancel("run-1", "alice")["status"] == "running"
    assert queue.cancelled == [("run-1", "alice")]
    try:
        runner.status("run-1", "bob")
    except KeyError:
        pass
    else:
        raise AssertionError("foreign owner must not read document ingest task")
