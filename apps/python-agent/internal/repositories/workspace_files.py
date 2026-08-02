"""Durable, owner-scoped source files for resumable long-running tasks."""

from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol


class WorkspaceFileRepository(Protocol):
    def stage(
        self,
        content: bytes,
        *,
        owner_id: str,
        filename: str,
        content_type: str = "",
        kind: str = "upload",
    ) -> Dict[str, Any]:
        ...

    def mark(
        self,
        file_id: str,
        *,
        owner_id: str,
        status: str,
        document_id: str = "",
        error: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        ...

    def get(self, file_id: str, *, owner_id: str) -> Optional[Dict[str, Any]]:
        ...

    def list(self, *, owner_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        ...

    def find_by_document(self, document_id: str, *, owner_id: str) -> List[Dict[str, Any]]:
        ...

    def path_for(self, file_id: str, *, owner_id: str) -> Optional[Path]:
        ...


class InfrastructureWorkspaceFileRepository:
    ALLOWED_STATUSES = {"staged", "indexing", "indexed", "available", "failed", "deleted"}

    def __init__(self, infrastructure: Any, *, root: Path, enabled: bool = False):
        self.infrastructure = infrastructure
        self.root = Path(root).expanduser().resolve()
        self.enabled = bool(enabled)

    def stage(
        self,
        content: bytes,
        *,
        owner_id: str,
        filename: str,
        content_type: str = "",
        kind: str = "upload",
    ) -> Dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("文件工作区未启用")
        if not isinstance(content, bytes) or not content:
            raise ValueError("工作区文件内容不能为空")
        owner = str(owner_id or "default_user")
        safe_name = Path(str(filename or "upload.bin").replace("\\", "/")).name or "upload.bin"
        safe_kind = str(kind or "upload").strip().lower()
        if safe_kind not in {"upload", "artifact", "report"}:
            raise ValueError("不支持的工作区文件类型")
        digest = hashlib.sha256(content).hexdigest()
        owner_hash = hashlib.sha256(owner.encode("utf-8")).hexdigest()[:16]
        file_id = f"wf_{owner_hash}_{safe_kind}_{digest[:20]}"
        owner_dir = self.root / owner_hash
        self._ensure_owner_dir(owner_dir)
        target = owner_dir / f"{file_id}.source"
        if target.is_symlink():
            raise RuntimeError("工作区目标不能是符号链接")
        created = False
        if not target.exists():
            self._atomic_write(target, content)
            created = True
        relative_path = target.relative_to(self.root).as_posix()
        record = {
            "file_id": file_id,
            "user_id": owner,
            "kind": safe_kind,
            "filename": safe_name,
            "content_type": str(content_type or "application/octet-stream"),
            "sha256": digest,
            "size_bytes": len(content),
            "storage_path": relative_path,
            "status": "staged",
            "document_id": "",
            "error": "",
            "metadata": {},
        }
        writer = getattr(self.infrastructure, "upsert_workspace_file", None)
        if not callable(writer):
            raise RuntimeError("文件工作区元数据存储不可用")
        try:
            saved = writer(record)
        except Exception:
            if created:
                target.unlink(missing_ok=True)
            raise
        if not isinstance(saved, dict):
            if created:
                target.unlink(missing_ok=True)
            raise RuntimeError("文件工作区元数据写入失败")
        return saved

    def stage_for_run(
        self,
        content: bytes,
        *,
        owner_id: str,
        filename: str,
        run_id: str,
        run_kind: str,
        lease_owner: str,
        content_type: str = "application/octet-stream",
        kind: str = "artifact",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Atomically expose an artifact only while its Worker owns the lease."""
        if not self.enabled:
            raise RuntimeError("文件工作区未启用")
        if not isinstance(content, bytes) or not content:
            raise ValueError("工作区文件内容不能为空")
        safe_kind = str(kind or "artifact").strip().lower()
        if safe_kind not in {"artifact", "report"}:
            raise ValueError("后台任务只能发布 artifact 或 report")
        owner = str(owner_id or "default_user")
        safe_name = Path(str(filename or "artifact.bin").replace("\\", "/")).name or "artifact.bin"
        digest = hashlib.sha256(content).hexdigest()
        owner_hash = hashlib.sha256(owner.encode("utf-8")).hexdigest()[:16]
        file_id = f"wf_{owner_hash}_{safe_kind}_{digest[:20]}"
        owner_dir = self.root / owner_hash
        self._ensure_owner_dir(owner_dir)
        target = owner_dir / f"{file_id}.source"
        if target.is_symlink():
            raise RuntimeError("工作区目标不能是符号链接")
        created = False
        if not target.exists():
            self._atomic_write(target, content)
            created = True
        record = {
            "file_id": file_id,
            "user_id": owner,
            "kind": safe_kind,
            "filename": safe_name,
            "content_type": str(content_type or "application/octet-stream"),
            "sha256": digest,
            "size_bytes": len(content),
            "storage_path": target.relative_to(self.root).as_posix(),
            "status": "available",
            "document_id": "",
            "error": "",
            "metadata": {"run_id": run_id, "run_kind": run_kind, **dict(metadata or {})},
        }
        writer = getattr(self.infrastructure, "upsert_workspace_file_for_run", None)
        if not callable(writer):
            if created:
                target.unlink(missing_ok=True)
            raise RuntimeError("工作区不支持租约守卫发布")
        saved = writer(record, run_id=run_id, run_kind=run_kind, lease_owner=lease_owner)
        if not isinstance(saved, dict) and created:
            target.unlink(missing_ok=True)
        return saved

    def mark(
        self,
        file_id: str,
        *,
        owner_id: str,
        status: str,
        document_id: str = "",
        error: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        normalized = str(status or "").strip().lower()
        if normalized not in self.ALLOWED_STATUSES:
            raise ValueError(f"不支持的文件状态: {normalized}")
        writer = getattr(self.infrastructure, "update_workspace_file", None)
        if not self.enabled or not callable(writer):
            return None
        return writer(
            str(file_id or ""),
            str(owner_id or "default_user"),
            normalized,
            document_id=str(document_id or ""),
            error=str(error or "")[:2000],
            metadata=dict(metadata or {}),
        )

    def get(self, file_id: str, *, owner_id: str) -> Optional[Dict[str, Any]]:
        reader = getattr(self.infrastructure, "get_workspace_file", None)
        if not self.enabled or not callable(reader):
            return None
        return reader(str(file_id or ""), str(owner_id or "default_user"))

    def list(self, *, owner_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        reader = getattr(self.infrastructure, "list_workspace_files", None)
        if not self.enabled or not callable(reader):
            return []
        return list(reader(str(owner_id or "default_user"), limit=max(1, min(int(limit or 50), 200))) or [])

    def find_by_document(self, document_id: str, *, owner_id: str) -> List[Dict[str, Any]]:
        reader = getattr(self.infrastructure, "find_workspace_files_by_document", None)
        if not self.enabled or not callable(reader):
            return []
        return list(reader(str(document_id or ""), str(owner_id or "default_user")) or [])

    def path_for(self, file_id: str, *, owner_id: str) -> Optional[Path]:
        row = self.get(file_id, owner_id=owner_id)
        if not row:
            return None
        relative = Path(str(row.get("storage_path") or ""))
        if relative.is_absolute():
            return None
        candidate = (self.root / relative).resolve()
        if candidate == self.root or self.root not in candidate.parents or candidate.is_symlink():
            return None
        return candidate if candidate.is_file() else None

    def delete(self, file_id: str, *, owner_id: str) -> bool:
        row = self.get(file_id, owner_id=owner_id)
        path = self.path_for(file_id, owner_id=owner_id)
        if not row or path is None:
            return False
        tombstone = path.with_name(f".{path.name}.deleting-{uuid.uuid4().hex}")
        os.replace(path, tombstone)
        remover = getattr(self.infrastructure, "delete_workspace_file", None)
        deleted = bool(callable(remover) and remover(str(file_id or ""), str(owner_id or "default_user")))
        if not deleted:
            os.replace(tombstone, path)
            return False
        tombstone.unlink(missing_ok=True)
        return True

    def cleanup_expired(self, *, owner_id: str, retention_days: int, limit: int = 200) -> Dict[str, Any]:
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, int(retention_days or 30)))
        deleted: List[str] = []
        skipped: List[str] = []
        for row in self.list(owner_id=owner_id, limit=limit):
            if str(row.get("kind") or "") not in {"artifact", "report"}:
                continue
            raw_updated = str(row.get("updated_at") or row.get("created_at") or "")
            try:
                updated = datetime.fromisoformat(raw_updated.replace("Z", "+00:00"))
                if updated.tzinfo is None:
                    updated = updated.replace(tzinfo=timezone.utc)
            except ValueError:
                skipped.append(str(row.get("file_id") or ""))
                continue
            if updated > cutoff:
                continue
            file_id = str(row.get("file_id") or "")
            if self.delete(file_id, owner_id=owner_id):
                deleted.append(file_id)
            else:
                skipped.append(file_id)
        return {"deleted": deleted, "skipped": skipped, "retention_days": max(1, int(retention_days or 30))}

    def _ensure_owner_dir(self, owner_dir: Path) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise RuntimeError("工作区根目录不能是符号链接")
        owner_dir.mkdir(parents=True, exist_ok=True)
        resolved = owner_dir.resolve()
        if owner_dir.is_symlink() or self.root not in resolved.parents:
            raise RuntimeError("工作区用户目录越界")

    @staticmethod
    def _atomic_write(target: Path, content: bytes) -> None:
        descriptor, temporary = tempfile.mkstemp(prefix=".staging-", dir=str(target.parent))
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
