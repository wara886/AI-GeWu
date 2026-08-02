from __future__ import annotations

from internal.services import DocumentDeletionService


class Workspace:
    def __init__(self):
        self.rows = {
            ("alice", "file-1"): {
                "file_id": "file-1",
                "user_id": "alice",
                "kind": "upload",
                "document_id": "doc-1",
                "status": "indexed",
            },
            ("bob", "file-2"): {
                "file_id": "file-2",
                "user_id": "bob",
                "kind": "upload",
                "document_id": "doc-1",
                "status": "indexed",
            },
        }
        self.delete_ok = True
        self.marks = []

    def find_by_document(self, document_id, *, owner_id):
        return [
            dict(row)
            for (owner, _), row in self.rows.items()
            if owner == owner_id and row["document_id"] == document_id
        ]

    def get(self, file_id, *, owner_id):
        row = self.rows.get((owner_id, file_id))
        return dict(row) if row else None

    def delete(self, file_id, *, owner_id):
        if not self.delete_ok:
            return False
        return self.rows.pop((owner_id, file_id), None) is not None

    def mark(self, file_id, *, owner_id, status, error="", metadata=None, **_kwargs):
        row = self.rows.get((owner_id, file_id))
        if not row:
            return None
        row.update(status=status, error=error, metadata=metadata or {})
        self.marks.append((owner_id, file_id, status))
        return dict(row)


class Infrastructure:
    def __init__(self, status="completed"):
        self.status = status
        self.calls = []

    def delete_uploaded_document_status(self, document_id, owner_id):
        self.calls.append((document_id, owner_id))
        return {"status": self.status, "deleted_chunks": 4, "error": "retry" if self.status != "completed" else ""}


def test_document_deletion_cascades_owner_scoped_source_after_indexes():
    workspace = Workspace()
    infrastructure = Infrastructure()
    service = DocumentDeletionService(infrastructure, workspace)

    result = service.delete_document("doc-1", owner_id="alice")

    assert result["success"] is True
    assert result["deleted_workspace_files"] == ["file-1"]
    assert ("alice", "file-1") not in workspace.rows
    assert ("bob", "file-2") in workspace.rows
    assert infrastructure.calls == [("doc-1", "alice")]


def test_document_deletion_keeps_source_when_index_deletion_is_incomplete():
    workspace = Workspace()
    infrastructure = Infrastructure(status="pending_retry")
    service = DocumentDeletionService(infrastructure, workspace)

    result = service.delete_document("doc-1", owner_id="alice")

    assert result["success"] is False
    assert result["status"] == "pending_retry"
    assert ("alice", "file-1") in workspace.rows


def test_document_deletion_marks_observable_retry_when_source_cleanup_fails():
    workspace = Workspace()
    workspace.delete_ok = False
    service = DocumentDeletionService(Infrastructure(), workspace)

    result = service.delete_document("doc-1", owner_id="alice")

    assert result["success"] is False
    assert result["status"] == "pending_retry"
    assert result["failed_workspace_files"] == ["file-1"]
    assert workspace.rows[("alice", "file-1")]["status"] == "failed"
    assert workspace.rows[("alice", "file-1")]["metadata"]["deletion_retry"] is True


def test_document_deletion_stops_before_indexes_when_file_is_in_use():
    workspace = Workspace()
    infrastructure = Infrastructure()
    service = DocumentDeletionService(
        infrastructure,
        workspace,
        active_run_check=lambda row: row["file_id"] == "file-1",
    )

    result = service.delete_document("doc-1", owner_id="alice")

    assert result["status"] == "in_use"
    assert infrastructure.calls == []
    assert ("alice", "file-1") in workspace.rows
