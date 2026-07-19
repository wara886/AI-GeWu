"""Lease-guarded research report and sandbox background tasks."""

from __future__ import annotations

import threading
import uuid
from typing import Any, Dict, Optional

RESEARCH_REPORT_KIND = "research_report"


class BackgroundTaskService:
    def __init__(self, infrastructure: Any, run_queue: Any, *, kind: str):
        self.infrastructure = infrastructure
        self.run_queue = run_queue
        self.kind = kind

    def status(self, run_id: str, owner_id: str) -> Dict[str, Any]:
        row = self.infrastructure.get_background_run(run_id, str(owner_id or "default_user"), self.kind)
        if not row:
            raise KeyError("后台任务不存在")
        return row

    def cancel(self, run_id: str, owner_id: str) -> Dict[str, Any]:
        owner = str(owner_id or "default_user")
        if not self.infrastructure.get_background_run(run_id, owner, self.kind):
            raise KeyError("后台任务不存在")
        self.run_queue.cancel(run_id, owner)
        return self.status(run_id, owner)

    def events(self, run_id: str, owner_id: str, *, after_seq: int = 0) -> list[Dict[str, Any]]:
        self.status(run_id, owner_id)
        return list(self.infrastructure.list_background_run_events(run_id, after_seq=after_seq) or [])

    def _event(self, run_id: str, event: str, payload: Dict[str, Any], lease_owner: str = "") -> bool:
        return bool(self.infrastructure.append_background_run_event(
            run_id, self.kind, event, payload, lease_owner=lease_owner,
        ))

    def _owns(self, run_id: str, lease_owner: str) -> bool:
        return bool(self.infrastructure.owns_background_run(run_id, self.kind, lease_owner))


class ResearchReportService(BackgroundTaskService):
    def __init__(self, agent: Any, infrastructure: Any, workspace: Any, run_queue: Any):
        super().__init__(infrastructure, run_queue, kind=RESEARCH_REPORT_KIND)
        self.agent = agent
        self.workspace = workspace

    def submit(self, query: str, owner_id: str) -> Dict[str, Any]:
        cleaned = str(query or "").strip()
        if not cleaned:
            raise ValueError("研究问题不能为空")
        owner = str(owner_id or "default_user")
        run_id = f"research_{uuid.uuid4().hex}"
        self.run_queue.enqueue(run_id, owner, {"query": cleaned})
        self._event(run_id, "queued", {"stage": "queued", "progress": 0, "message": "研究任务已排队"})
        return {"task_id": run_id, "kind": self.kind, "status": "queued", "accepted": True}

    def run_queued(self, job: Dict[str, Any]) -> str:
        run_id = str(job.get("run_id") or "")
        owner = str(job.get("user_id") or "default_user")
        lease_owner = str(job.get("lease_owner") or "")
        cancel_event = job.get("lease_lost_event") or threading.Event()
        query = str((job.get("payload") or {}).get("query") or "").strip()
        try:
            if not query or not self._owns(run_id, lease_owner):
                return "interrupted"
            self._event(run_id, "stage", {
                "stage": "research", "progress": 12, "message": "Research Agent 正在整理证据",
            }, lease_owner)
            with self.agent.request_lock(owner):
                self.agent._ensure_user_context(owner)
                self.agent._activate_light_request_context(owner)
                self.agent._request_local.cancel_event = cancel_event
                answer, steps = self.agent._run_subagents(query, run_id)
            if cancel_event.is_set() or not self._owns(run_id, lease_owner):
                return "interrupted"
            self._event(run_id, "stage", {
                "stage": "report", "progress": 82, "message": "正在整理 Markdown 报告",
            }, lease_owner)
            observations = [
                str(getattr(step, "content", "") or "").strip()
                for step in steps
                if str(getattr(getattr(step, "type", ""), "value", getattr(step, "type", ""))).lower() == "observation"
            ]
            report = self._render_report(query, answer, observations)
            artifact = self.workspace.stage_for_run(
                report.encode("utf-8"),
                owner_id=owner,
                filename=f"研究报告_{run_id[-8:]}.md",
                content_type="text/markdown; charset=utf-8",
                kind="report",
                run_id=run_id,
                run_kind=self.kind,
                lease_owner=lease_owner,
                metadata={"query": query, "format": "markdown"},
            )
            if not artifact:
                return "interrupted"
            result = {
                "answer": answer,
                "artifact_id": artifact.get("file_id"),
                "artifact_name": artifact.get("filename"),
                "step_count": len(steps),
            }
            if not self.infrastructure.set_background_run_result(
                run_id, self.kind, result, lease_owner=lease_owner,
            ):
                return "interrupted"
            self._event(run_id, "completed", {
                "stage": "completed", "progress": 100, "message": "研究报告已生成",
                "artifact_id": artifact.get("file_id"),
            }, lease_owner)
            return "completed"
        except Exception as exc:
            if self._owns(run_id, lease_owner):
                self._event(run_id, "failed", {
                    "stage": "failed", "progress": 100, "message": str(exc),
                }, lease_owner)
                raise
            return "interrupted"

    @staticmethod
    def _render_report(query: str, answer: str, observations: list[str]) -> str:
        sections = [f"# {query}", "", "## 结论", "", str(answer or "暂无结论").strip()]
        evidence = [item for item in observations if item and item != answer]
        if evidence:
            sections.extend(["", "## Agent 工作记录", ""])
            for index, item in enumerate(evidence, 1):
                sections.extend([f"### 阶段 {index}", "", item])
        sections.extend(["", "## 说明", "", "本报告由 Research / Writer / Review Agent 协作生成，结论仍应结合原始证据复核。", ""])
        return "\n".join(sections)

