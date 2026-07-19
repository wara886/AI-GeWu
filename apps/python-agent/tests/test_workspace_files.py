from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from config.config import APIConfig
from internal.repositories import InfrastructureWorkspaceFileRepository


class FakeInfrastructure:
    def __init__(self):
        self.rows = {}
        self.lock = threading.Lock()

    def upsert_workspace_file(self, record):
        key = (record["user_id"], record["kind"], record["sha256"])
        with self.lock:
            existing = self.rows.get(key)
            row = {
                **(existing or {}),
                **record,
                "file_id": (existing or record)["file_id"],
                "status": "staged",
                "document_id": "",
                "error": "",
            }
            self.rows[key] = row
            return dict(row)

    def update_workspace_file(self, file_id, owner_id, status, *, document_id="", error="", metadata=None):
        with self.lock:
            for key, row in self.rows.items():
                if row["file_id"] != file_id or row["user_id"] != owner_id:
                    continue
                row.update({"status": status, "error": error})
                if document_id:
                    row["document_id"] = document_id
                row["metadata"] = {**(row.get("metadata") or {}), **(metadata or {})}
                self.rows[key] = row
                return dict(row)
        return None

    def get_workspace_file(self, file_id, owner_id):
        return next(
            (dict(row) for row in self.rows.values() if row["file_id"] == file_id and row["user_id"] == owner_id),
            None,
        )

    def list_workspace_files(self, owner_id, limit=50):
        return [dict(row) for row in self.rows.values() if row["user_id"] == owner_id][:limit]

    def delete_workspace_file(self, file_id, owner_id):
        with self.lock:
            key = next((key for key, row in self.rows.items() if row["file_id"] == file_id and row["user_id"] == owner_id), None)
            if key is None:
                return False
            del self.rows[key]
            return True


def repository(tmp_path: Path, *, enabled: bool = True):
    infrastructure = FakeInfrastructure()
    return InfrastructureWorkspaceFileRepository(infrastructure, root=tmp_path, enabled=enabled), infrastructure


def test_workspace_is_disabled_by_default():
    repo, _infrastructure = repository(Path("unused"), enabled=False)

    with pytest.raises(RuntimeError, match="未启用"):
        repo.stage(b"content", owner_id="alice", filename="notes.md")

    assert APIConfig().file_workspace_enabled is False


def test_workspace_stages_atomically_and_sanitizes_filename(tmp_path):
    repo, _infrastructure = repository(tmp_path)

    row = repo.stage(
        b"durable source",
        owner_id="alice",
        filename="../../private/notes.md",
        content_type="text/markdown",
    )
    path = repo.path_for(row["file_id"], owner_id="alice")

    assert row["filename"] == "notes.md"
    assert path is not None and path.read_bytes() == b"durable source"
    assert path.parent.parent == tmp_path.resolve()
    assert not list(path.parent.glob(".staging-*"))


def test_workspace_deduplicates_per_owner_and_isolates_other_users(tmp_path):
    repo, infrastructure = repository(tmp_path)

    first = repo.stage(b"same", owner_id="alice", filename="a.pdf")
    duplicate = repo.stage(b"same", owner_id="alice", filename="renamed.txt")
    artifact = repo.stage(b"same", owner_id="alice", filename="result.pdf", kind="artifact")
    foreign = repo.stage(b"same", owner_id="bob", filename="a.pdf")

    assert duplicate["file_id"] == first["file_id"]
    assert artifact["file_id"] != first["file_id"]
    assert foreign["file_id"] != first["file_id"]
    assert len(infrastructure.rows) == 3
    assert repo.get(first["file_id"], owner_id="bob") is None
    assert repo.path_for(first["file_id"], owner_id="bob") is None
    assert {row["file_id"] for row in repo.list(owner_id="alice")} == {first["file_id"], artifact["file_id"]}
    assert len(list(tmp_path.rglob("*.source"))) == 3


def test_workspace_status_updates_are_owner_scoped(tmp_path):
    repo, _infrastructure = repository(tmp_path)
    row = repo.stage(b"source", owner_id="alice", filename="source.txt")

    assert repo.mark(row["file_id"], owner_id="bob", status="indexed") is None
    updated = repo.mark(
        row["file_id"], owner_id="alice", status="indexed",
        document_id="doc-1", metadata={"chunk_count": 4},
    )

    assert updated["status"] == "indexed"
    assert updated["document_id"] == "doc-1"
    assert updated["metadata"]["chunk_count"] == 4
    with pytest.raises(ValueError, match="不支持"):
        repo.mark(row["file_id"], owner_id="alice", status="running")


def test_workspace_rejects_metadata_path_escape_and_symlink(tmp_path):
    repo, infrastructure = repository(tmp_path)
    row = repo.stage(b"source", owner_id="alice", filename="source.txt")
    stored = next(iter(infrastructure.rows.values()))
    stored["storage_path"] = "../outside.txt"

    assert repo.path_for(row["file_id"], owner_id="alice") is None

    stored["storage_path"] = "linked.txt"
    outside = tmp_path.parent / "outside-workspace.txt"
    outside.write_text("outside", encoding="utf-8")
    (tmp_path / "linked.txt").symlink_to(outside)
    assert repo.path_for(row["file_id"], owner_id="alice") is None


def test_workspace_removes_new_file_when_metadata_write_fails(tmp_path):
    repo, infrastructure = repository(tmp_path)
    infrastructure.upsert_workspace_file = lambda _record: None

    with pytest.raises(RuntimeError, match="元数据写入失败"):
        repo.stage(b"orphan", owner_id="alice", filename="orphan.pdf")

    assert not list(tmp_path.rglob("*.source"))


def test_workspace_guarded_stage_removes_new_file_when_lease_publish_fails(tmp_path):
    repo, infrastructure = repository(tmp_path)
    infrastructure.upsert_workspace_file_for_run = lambda *_args, **_kwargs: None
    row = repo.stage_for_run(
        b"report",
        owner_id="alice",
        filename="report.md",
        run_id="run-1",
        run_kind="research_report",
        lease_owner="lease-1",
        kind="report",
    )
    assert row is None
    assert not list(tmp_path.rglob("*.source"))


def test_workspace_delete_is_owner_scoped_and_removes_file(tmp_path):
    repo, _infrastructure = repository(tmp_path)
    row = repo.stage(b"artifact", owner_id="alice", filename="result.json", kind="artifact")
    path = repo.path_for(row["file_id"], owner_id="alice")

    assert repo.delete(row["file_id"], owner_id="bob") is False
    assert path is not None and path.exists()
    assert repo.delete(row["file_id"], owner_id="alice") is True
    assert not path.exists()
    assert repo.get(row["file_id"], owner_id="alice") is None


def test_workspace_delete_restores_file_when_metadata_delete_fails(tmp_path):
    repo, infrastructure = repository(tmp_path)
    row = repo.stage(b"artifact", owner_id="alice", filename="result.json", kind="artifact")
    path = repo.path_for(row["file_id"], owner_id="alice")
    infrastructure.delete_workspace_file = lambda *_args: False

    assert repo.delete(row["file_id"], owner_id="alice") is False
    assert path is not None and path.read_bytes() == b"artifact"


def test_workspace_cleanup_only_removes_expired_outputs(tmp_path):
    repo, infrastructure = repository(tmp_path)
    upload = repo.stage(b"source", owner_id="alice", filename="source.md", kind="upload")
    artifact = repo.stage(b"result", owner_id="alice", filename="result.json", kind="artifact")
    old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    for row in infrastructure.rows.values():
        row["updated_at"] = old

    result = repo.cleanup_expired(owner_id="alice", retention_days=30)

    assert result["deleted"] == [artifact["file_id"]]
    assert repo.get(upload["file_id"], owner_id="alice") is not None
