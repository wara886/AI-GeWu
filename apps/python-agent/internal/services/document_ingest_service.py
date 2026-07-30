"""Lease-guarded background ingestion for durable workspace source files."""

from __future__ import annotations

import uuid
from typing import Any, Dict

from internal.attachments import StructuredAttachmentParser


DOCUMENT_INGEST_KIND = "document_ingest"


class DocumentIngestService:
    def __init__(self, agent: Any, infrastructure: Any, workspace: Any, run_queue: Any):
        self.agent = agent
        self.infrastructure = infrastructure
        self.workspace = workspace
        self.run_queue = run_queue
        self.parser = StructuredAttachmentParser()

    def submit(self, file_id: str, owner_id: str) -> Dict[str, Any]:
        owner = str(owner_id or "default_user")
        row = self.workspace.get(file_id, owner_id=owner)
        if not row or self.workspace.path_for(file_id, owner_id=owner) is None:
            raise KeyError("工作区原文件不存在")
        run_id = f"doc_ingest_{uuid.uuid4().hex}"
        self.workspace.mark(
            file_id,
            owner_id=owner,
            status="staged",
            metadata={"run_id": run_id, "stage": "queued"},
        )
        self.run_queue.enqueue(run_id, owner, {"file_id": file_id})
        self._event(run_id, "queued", {
            "stage": "queued", "progress": 0, "message": "文档已进入后台入库队列",
        })
        return {"task_id": run_id, "file_id": file_id, "status": "queued", "accepted": True}

    def status(self, run_id: str, owner_id: str) -> Dict[str, Any]:
        owner = str(owner_id or "default_user")
        run = self.infrastructure.get_background_run(run_id, owner, DOCUMENT_INGEST_KIND)
        if not run:
            raise KeyError("文档入库任务不存在")
        file_id = str((run.get("payload") or {}).get("file_id") or "")
        file_row = self.workspace.get(file_id, owner_id=owner) if file_id else None
        return {"task_id": run_id, "status": run.get("status"), "run": run, "file": file_row or {}}

    def cancel(self, run_id: str, owner_id: str) -> Dict[str, Any]:
        owner = str(owner_id or "default_user")
        run = self.infrastructure.get_background_run(run_id, owner, DOCUMENT_INGEST_KIND)
        if not run:
            raise KeyError("文档入库任务不存在")
        self.run_queue.cancel(run_id, owner)
        self._event(run_id, "cancelled", {
            "stage": "cancelled", "progress": 100, "message": "文档入库已取消",
        })
        return self.status(run_id, owner)

    def run_queued(self, job: Dict[str, Any]) -> str:
        run_id = str(job.get("run_id") or "")
        owner = str(job.get("user_id") or "default_user")
        lease_owner = str(job.get("lease_owner") or "")
        cancel_event = job.get("lease_lost_event")
        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        file_id = str(payload.get("file_id") or "")
        doc_id = ""
        try:
            row = self.workspace.get(file_id, owner_id=owner)
            source_path = self.workspace.path_for(file_id, owner_id=owner)
            if not row or source_path is None:
                raise RuntimeError("工作区原文件不存在")
            content = source_path.read_bytes()
            self._event(run_id, "stage", {
                "stage": "extract", "progress": 12, "message": "正在解析文档正文",
            }, lease_owner)
            parsed = self.parser.parse(
                str(row.get("filename") or "upload.txt"), content, str(row.get("content_type") or ""),
            )
            text = parsed.evidence_text()
            if not text.strip():
                warning = parsed.warnings[0] if parsed.warnings else "文件内容为空"
                raise RuntimeError(warning)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("文档入库租约已失效")
            if not self._owns(run_id, lease_owner):
                raise InterruptedError("文档入库租约已失效")
            doc_id = self.agent.rag.document_id(text, owner)
            if self.infrastructure.has_published_rag_document(doc_id, owner):
                self.workspace.mark(
                    file_id, owner_id=owner, status="indexed", document_id=doc_id,
                    metadata={
                        "run_id": run_id, "stage": "completed", "deduplicated": True,
                        "parser": parsed.parser, "document_kind": parsed.kind,
                        "element_count": len(parsed.elements), "warnings": parsed.warnings,
                        "sha256": parsed.sha256,
                    },
                )
                self._event(run_id, "completed", {
                    "stage": "completed", "progress": 100, "message": "文档已存在，复用现有索引",
                }, lease_owner)
                return "completed"
            self.infrastructure.discard_staged_rag_document(doc_id, owner)
            self.workspace.mark(
                file_id, owner_id=owner, status="indexing",
                metadata={"run_id": run_id, "stage": "indexing"},
            )
            self._event(run_id, "stage", {
                "stage": "indexing", "progress": 35, "message": "正在生成并写入检索切片",
            }, lease_owner)
            chunk_count = self.agent.rag_ingest(
                text,
                title=str(row.get("filename") or "Uploaded Document"),
                source_path="upload",
                owner_id=owner,
                visible=False,
                cancel_event=cancel_event,
            )
            if chunk_count <= 0:
                raise RuntimeError("文档未生成可入库 chunk")
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("文档入库租约已失效")
            published = self.infrastructure.publish_staged_rag_document(
                doc_id,
                owner,
                chunk_count,
                run_id=run_id,
                run_kind=DOCUMENT_INGEST_KIND,
                lease_owner=lease_owner,
            )
            if published != chunk_count:
                if not self._owns(run_id, lease_owner):
                    raise InterruptedError("文档入库租约已失效")
                raise RuntimeError(f"文档发布计数不一致：{published}/{chunk_count}")
            self.agent.rag._remember_upload_doc(doc_id, owner_id=owner)
            self.agent.rag.loaded = True
            self.workspace.mark(
                file_id,
                owner_id=owner,
                status="indexed",
                document_id=doc_id,
                metadata={
                    "run_id": run_id, "stage": "completed", "chunk_count": chunk_count,
                    "parser": parsed.parser, "document_kind": parsed.kind,
                    "element_count": len(parsed.elements), "warnings": parsed.warnings,
                    "sha256": parsed.sha256,
                },
            )
            self._event(run_id, "completed", {
                "stage": "completed", "progress": 100,
                "message": f"文档入库完成，共 {chunk_count} 个切片",
            }, lease_owner)
            return "completed"
        except InterruptedError:
            return "interrupted"
        except Exception as exc:
            if self._owns(run_id, lease_owner):
                if doc_id:
                    self.infrastructure.discard_staged_rag_document(doc_id, owner)
                self.workspace.mark(
                    file_id,
                    owner_id=owner,
                    status="failed",
                    error=str(exc),
                    metadata={"run_id": run_id, "stage": "failed"},
                )
                self._event(run_id, "failed", {
                    "stage": "failed", "progress": 100, "message": str(exc),
                }, lease_owner)
            return "failed"

    def _owns(self, run_id: str, lease_owner: str) -> bool:
        return bool(self.infrastructure.owns_background_run(run_id, DOCUMENT_INGEST_KIND, lease_owner))

    def _event(self, run_id: str, event: str, payload: Dict[str, Any], lease_owner: str = "") -> bool:
        writer = getattr(self.infrastructure, "append_background_run_event", None)
        if not callable(writer):
            return False
        return bool(writer(run_id, DOCUMENT_INGEST_KIND, event, payload, lease_owner=lease_owner))

    @staticmethod
    def _extract_text(filename: str, content: bytes) -> str:
        """Compatibility hook retained for local integrations and tests."""
        return StructuredAttachmentParser().parse(filename, content).evidence_text()
