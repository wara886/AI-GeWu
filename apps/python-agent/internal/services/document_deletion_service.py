"""Coordinated deletion for RAG indexes and durable upload sources."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional


class DocumentDeletionService:
    def __init__(
        self,
        infrastructure: Any,
        workspace_repository: Any,
        *,
        active_run_check: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ):
        self.infrastructure = infrastructure
        self.workspace_repository = workspace_repository
        self.active_run_check = active_run_check

    def delete_document(self, document_id: str, *, owner_id: str) -> Dict[str, Any]:
        owner = str(owner_id or "default_user")
        doc_id = str(document_id or "").strip()
        rows = self._document_rows(doc_id, owner)
        active = next(
            (row for row in rows if self.active_run_check and self.active_run_check(row)),
            None,
        )
        if active:
            return {
                "success": False,
                "status": "in_use",
                "document_id": doc_id,
                "file_id": str(active.get("file_id") or ""),
                "error": "后台任务仍在使用该文件，请先取消或等待完成",
            }

        rag_result = self._delete_indexes(doc_id, owner)
        if str(rag_result.get("status") or "") != "completed":
            return {**rag_result, "success": False, "document_id": doc_id}

        deleted_files = []
        failed_files = []
        for row in rows:
            file_id = str(row.get("file_id") or "")
            if self.workspace_repository.delete(file_id, owner_id=owner):
                deleted_files.append(file_id)
                continue
            failed_files.append(file_id)
            self.workspace_repository.mark(
                file_id,
                owner_id=owner,
                status="failed",
                error="知识库索引已删除，但原始文件清理失败，请重试删除。",
                metadata={"deletion_retry": True, "index_deleted": True},
            )

        if failed_files:
            return {
                **rag_result,
                "success": False,
                "status": "pending_retry",
                "document_id": doc_id,
                "deleted_workspace_files": deleted_files,
                "failed_workspace_files": failed_files,
                "error": "知识库索引已删除，但原始文件清理失败，请重试删除。",
            }
        return {
            **rag_result,
            "success": True,
            "status": "completed",
            "document_id": doc_id,
            "deleted_workspace_files": deleted_files,
        }

    def delete_workspace_file(self, file_id: str, *, owner_id: str) -> Dict[str, Any]:
        owner = str(owner_id or "default_user")
        row = self.workspace_repository.get(file_id, owner_id=owner)
        if not row:
            return {"success": False, "status": "not_found", "error": "工作区文件不存在"}
        if self.active_run_check and self.active_run_check(row):
            return {
                "success": False,
                "status": "in_use",
                "file_id": file_id,
                "error": "后台任务仍在使用该文件，请先取消或等待完成",
            }
        document_id = str(row.get("document_id") or "")
        if str(row.get("kind") or "") == "upload" and document_id:
            return self.delete_document(document_id, owner_id=owner)
        if self.workspace_repository.delete(file_id, owner_id=owner):
            return {"success": True, "status": "completed", "file_id": file_id}
        return {
            "success": False,
            "status": "pending_retry",
            "file_id": file_id,
            "error": "工作区文件删除失败，原文件已保留",
        }

    def _document_rows(self, document_id: str, owner_id: str):
        finder = getattr(self.workspace_repository, "find_by_document", None)
        if not document_id or not callable(finder):
            return []
        return list(finder(document_id, owner_id=owner_id) or [])

    def _delete_indexes(self, document_id: str, owner_id: str) -> Dict[str, Any]:
        delete_status = getattr(self.infrastructure, "delete_uploaded_document_status", None)
        if callable(delete_status):
            return dict(delete_status(document_id, owner_id=owner_id) or {})
        deleted = self.infrastructure.delete_uploaded_document(document_id)
        return {"deleted_chunks": deleted, "status": "completed"}
