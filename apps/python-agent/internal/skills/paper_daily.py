"""Trusted executor for the curated paper-daily-digest Skill.

The installed SKILL.md is instructional content.  Execution always uses the
versioned, allow-listed catalog scripts so a locally edited Skill cannot turn
into arbitrary code execution.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

from pypdf import PdfReader

from internal.llm.llm import Message


SKILL_ID = "paper-daily-digest"
ANALYSIS_SCHEMA_VERSION = 3
REPORT_RENDERER_VERSION = 2
TRACK_LABELS = {"non-imaging-optics": "非成像光学", "ai-agent": "Agent"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


class AnalysisJSONError(RuntimeError):
    """A safe-to-log JSON failure without retaining the model response body."""

    def __init__(self, message: str, *, raw_chars: int = 0, raw_sha256: str = ""):
        super().__init__(message)
        self.raw_chars = int(raw_chars or 0)
        self.raw_sha256 = str(raw_sha256 or "")


class PaperDailyDigestRunner:
    """Run one paper digest at a time and expose truthful task snapshots."""

    def __init__(
        self,
        *,
        llm: Any,
        skillhub: Any,
        app_root: str = "",
        output_root: str = "",
        enable_scheduler: bool = True,
        usage_recorder: Any = None,
        run_queue: Any = None,
    ):
        root = Path(app_root).resolve() if app_root else Path(__file__).resolve().parents[2]
        self.app_root = root
        self.output_root = Path(output_root).expanduser().resolve() if output_root else root / "papers"
        self.llm = llm
        self.skillhub = skillhub
        self.usage_recorder = usage_recorder
        self.run_queue = run_queue
        worker_count = max(2, min(8, int(os.environ.get("AGI_PAPER_GLOBAL_WORKERS") or 3)))
        self._executor = ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="paper-daily")
        self._lock = threading.RLock()
        self._user_locks: Dict[str, threading.Lock] = {}
        self._stop_event = threading.Event()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._tasks_path = self.output_root / "tasks.json"
        self._tasks: Dict[str, Dict[str, Any]] = self._load_tasks()
        self.retention_days = max(1, int(os.environ.get("AGI_PAPER_RETENTION_DAYS") or 30))
        self._schedule_path = self.output_root / "schedules.json"
        self._schedules = self._load_schedules()
        self._cleanup_expired_tasks()
        self._recover_incomplete_tasks()
        if enable_scheduler:
            threading.Thread(target=self._scheduler_loop, name="paper-daily-scheduler", daemon=True).start()

    def plan(self, *, user_id: str, run_date: str = "", per_track: int = 2) -> Dict[str, Any]:
        owner = str(user_id or "default_user")
        selected_date = self._validate_date(run_date)
        per_track = int(per_track)
        if per_track not in {1, 2}:
            raise ValueError("每个领域仅支持下载 1 或 2 篇论文")
        self._require_enabled(owner)
        run_dir = self._run_dir(owner, selected_date)
        return {
            "ok": True,
            "success": True,
            "skill_id": SKILL_ID,
            "mode": "dry-run",
            "date": selected_date,
            "papers_per_track": per_track,
            "paper_count": per_track * len(TRACK_LABELS),
            "tracks": list(TRACK_LABELS.values()),
            "run_dir": str(run_dir),
            "network_writes": False,
            "planned_artifacts": {
                "pdfs": per_track * len(TRACK_LABELS),
                "manifest": str(run_dir / "manifest.json"),
                "analysis": str(run_dir / "analysis.json"),
                "digest": str(run_dir / "digest.json"),
                "report": str(run_dir / f"星槎_论文前沿日报_{selected_date}.docx"),
                "figures": str(run_dir / "figures"),
            },
            "source_order": ["OpenAlex", "Semantic Scholar", "arXiv", "Crossref", "Unpaywall", "publisher/author OA"],
            "message": "预演完成：未联网、未下载、未写入论文文件。",
        }

    def start(
        self,
        *,
        user_id: str,
        run_date: str = "",
        per_track: int = 2,
        mailto: str = "",
        force_new: bool = False,
        retry_of: str = "",
    ) -> Dict[str, Any]:
        owner = str(user_id or "default_user")
        plan = self.plan(user_id=owner, run_date=run_date, per_track=per_track)
        contact = self._validate_mailto(mailto)
        with self._lock:
            dated_tasks = sorted(
                (
                    task for task in self._tasks.values()
                    if task.get("user_id") == owner and task.get("date") == plan["date"]
                ),
                key=lambda item: str(item.get("created_at") or ""),
                reverse=True,
            )
            for task in dated_tasks:
                if task.get("status") in {"queued", "running", "cancel_requested"}:
                    return self._public(task)

            matching = [
                task for task in dated_tasks
                if int(task.get("papers_per_track") or 2) == int(plan["papers_per_track"])
            ]
            if not retry_of and not force_new:
                retry_source = next(
                    (
                        task for task in matching
                        if task.get("status") in {"failed", "cancelled", "interrupted"}
                    ),
                    None,
                )
                if retry_source is not None:
                    retry_of = str(retry_source.get("task_id") or "")
            invalid_completed: list[Dict[str, Any]] = []
            for task in matching:
                if task.get("status") != "completed":
                    continue
                reusable = self._completed_task_is_reusable(task)
                if not force_new and reusable:
                    self._cleanup_unreferenced_pdfs(task)
                    reused = self._public(task)
                    paper_count = int(task.get("paper_count") or plan["paper_count"])
                    reused.update({
                        "reused_existing": True,
                        "message": f"今日论文日报已经完成，直接复用现有 {paper_count} 篇论文和 Word，不再重复下载。",
                    })
                    return reused
                if not reusable and not force_new:
                    invalid_completed.append(task)
            if not force_new and not retry_of:
                migration_source = next(
                    (
                        task for task in invalid_completed
                        if self._retry_manifest_from_task(task, int(plan["paper_count"])) is not None
                    ),
                    None,
                )
                if migration_source is not None:
                    retry_of = str(migration_source.get("task_id") or "")
            task_id = f"skill_{uuid.uuid4().hex}"
            now = self._now()
            run_dir = self._task_run_dir(owner, plan["date"], task_id)
            task = {
                "ok": True,
                "success": True,
                "task_id": task_id,
                "skill_id": SKILL_ID,
                "user_id": owner,
                "owner_hash": self._owner_hash(owner),
                "date": plan["date"],
                "papers_per_track": int(plan["papers_per_track"]),
                "paper_count": int(plan["paper_count"]),
                "force_new": bool(force_new),
                "retry_of": str(retry_of or ""),
                "status": "queued",
                "stage": "queued",
                "progress": 0,
                "run_dir": str(run_dir),
                "created_at": now,
                "updated_at": now,
                "stage_started_at": now,
                "started_at": "",
                "finished_at": "",
                "error": "",
                "artifacts": {},
                "trace": [{"stage": "queued", "at": now, "message": "论文日报任务已进入队列"}],
                "stage_timings_ms": {},
            }
            self._tasks[task_id] = task
            if retry_of:
                retry_source_task = self._tasks.get(str(retry_of))
                if retry_source_task and retry_source_task.get("user_id") == owner:
                    retry_source_task.update({
                        "success": False,
                        "status": "superseded",
                        "stage": "superseded",
                        "superseded_by": task_id,
                        "updated_at": now,
                        "finished_at": str(retry_source_task.get("finished_at") or now),
                    })
                    retry_source_task.setdefault("trace", []).append({
                        "stage": "superseded", "at": now,
                        "message": f"重试任务已由不可变任务 {task_id} 接替",
                    })
            for previous in invalid_completed:
                previous.update({
                    "success": False,
                    "status": "superseded",
                    "stage": "superseded",
                    "superseded_by": task_id,
                    "updated_at": now,
                    "finished_at": str(previous.get("finished_at") or now),
                    "error": "completed 状态对应的产物缺失、schema 过期或渲染器校验失败",
                })
                previous.setdefault("trace", []).append({
                    "stage": "superseded",
                    "at": now,
                    "message": f"产物校验失败，已由不可变任务 {task_id} 替代",
                })
            self._cancel_events[task_id] = threading.Event()
            self._persist_tasks_locked()
        self._submit_task(task_id, owner, contact)
        return self._public(task)

    def _submit_task(self, task_id: str, user_id: str, mailto: str) -> None:
        if self.run_queue is not None:
            self.run_queue.enqueue(task_id, user_id, {"mailto": mailto})
            return
        self._executor.submit(self._run_for_user, task_id, mailto)

    def run_queued(self, job: Dict[str, Any]) -> str:
        task_id = str(job.get("run_id") or "")
        user_id = str(job.get("user_id") or "default_user")
        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        lease_lost = job.get("lease_lost_event")
        if all(callable(getattr(lease_lost, name, None)) for name in ("is_set", "set", "wait")):
            with self._lock:
                current = self._cancel_events.setdefault(task_id, threading.Event())
                task = self._tasks.get(task_id) or {}
                if current.is_set() and task.get("status") == "cancel_requested":
                    lease_lost.set()
                self._cancel_events[task_id] = lease_lost
        self._run_for_user(task_id, str(payload.get("mailto") or ""))
        return str(self.status(task_id, user_id=user_id).get("status") or "failed")

    def status(self, task_id: str, *, user_id: str) -> Dict[str, Any]:
        with self._lock:
            task = self._tasks.get(str(task_id or ""))
            if not task or not self._owns(task, user_id):
                raise KeyError("论文日报任务不存在")
            return self._public(task)

    def list_tasks(self, *, user_id: str, limit: int = 50) -> list[Dict[str, Any]]:
        owner = str(user_id or "default_user")
        bounded = max(1, min(int(limit or 50), 200))
        with self._lock:
            tasks = [
                self._public(task)
                for task in self._tasks.values()
                if self._owns(task, owner)
            ]
        tasks.sort(
            key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""),
            reverse=True,
        )
        return tasks[:bounded]

    def cancel(self, task_id: str, *, user_id: str) -> Dict[str, Any]:
        with self._lock:
            task = self._tasks.get(str(task_id or ""))
            if not task or not self._owns(task, user_id):
                raise KeyError("论文日报任务不存在")
            if task.get("status") not in {"queued", "running", "cancel_requested"}:
                return self._public(task)
            self._cancel_events.setdefault(task_id, threading.Event()).set()
            task.update({"status": "cancel_requested", "stage": "cancel_requested", "updated_at": self._now()})
            task.setdefault("trace", []).append({"stage": "cancel_requested", "at": task["updated_at"], "message": "已请求取消，正在停止当前阶段"})
            self._persist_tasks_locked()
            return self._public(task)

    def retry(self, task_id: str, *, user_id: str) -> Dict[str, Any]:
        with self._lock:
            task = self._tasks.get(str(task_id or ""))
            if not task or not self._owns(task, user_id):
                raise KeyError("论文日报任务不存在")
            if task.get("status") not in {"failed", "cancelled", "interrupted"}:
                raise ValueError("只能重试失败、已取消或被中断的任务")
            run_date = str(task.get("date") or "")
            per_track = int(task.get("papers_per_track") or 2)
            force_new = bool(task.get("force_new"))
        return self.start(
            user_id=str(user_id or "default_user"),
            run_date=run_date,
            per_track=per_track,
            force_new=force_new,
            retry_of=str(task_id or ""),
        )

    def retry_latest(self, *, user_id: str) -> Dict[str, Any]:
        owner = str(user_id or "default_user")
        with self._lock:
            candidates = sorted(
                (
                    dict(task) for task in self._tasks.values()
                    if self._owns(task, owner)
                    and task.get("status") in {"failed", "cancelled", "interrupted"}
                ),
                key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""),
                reverse=True,
            )
        source = next(
            (
                task for task in candidates
                if self._retry_manifest_from_task(
                    task,
                    int(task.get("paper_count") or int(task.get("papers_per_track") or 2) * len(TRACK_LABELS)),
                ) is not None
            ),
            None,
        )
        if source is None:
            source = next((task for task in candidates if self._has_partial_retry_manifest(task)), None)
        if source is None:
            source = candidates[0] if candidates else None
        if source is None:
            raise ValueError("没有可恢复的论文日报失败任务；请运行今日任务")
        return self.retry(str(source.get("task_id") or ""), user_id=owner)

    def set_schedule(
        self,
        *,
        user_id: str,
        enabled: bool,
        time_local: str = "08:00",
        timezone: str = "Asia/Shanghai",
        mailto: str = "",
    ) -> Dict[str, Any]:
        owner = str(user_id or "default_user")
        self._require_enabled(owner)
        clock = self._validate_clock(time_local)
        zone = self._validate_timezone(timezone)
        contact = self._validate_mailto(mailto)
        key = self._owner_hash(owner)
        with self._lock:
            previous = dict(self._schedules.get(key) or {})
            item = {
                "user_id": owner,
                "enabled": bool(enabled),
                "time_local": clock,
                "timezone": zone,
                "mailto": contact,
                "last_run_date": str(previous.get("last_run_date") or ""),
                "last_task_id": str(previous.get("last_task_id") or ""),
                "last_error": "",
                "updated_at": self._now(),
            }
            self._schedules[key] = item
            self._persist_schedules_locked()
        return self._public_schedule(item)

    def get_schedule(self, *, user_id: str) -> Dict[str, Any]:
        owner = str(user_id or "default_user")
        key = self._owner_hash(owner)
        with self._lock:
            item = dict(self._schedules.get(key) or {})
        if not item:
            item = {
                "enabled": False,
                "time_local": "08:00",
                "timezone": "Asia/Shanghai",
                "last_run_date": "",
                "last_task_id": "",
                "last_error": "",
            }
        return self._public_schedule(item)

    def _scheduler_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._scheduler_tick()
            except Exception:
                pass
            self._stop_event.wait(20)

    def _scheduler_tick(self, now: Optional[datetime] = None) -> None:
        self._cleanup_expired_tasks(now)
        with self._lock:
            schedules = [(key, dict(value)) for key, value in self._schedules.items()]
        for key, item in schedules:
            if not bool(item.get("enabled")):
                continue
            try:
                zone = ZoneInfo(str(item.get("timezone") or "Asia/Shanghai"))
                local_now = now.astimezone(zone) if now is not None else datetime.now(zone)
                today = local_now.date().isoformat()
                scheduled_clock = str(item.get("time_local") or "08:00")
                # Catch up once on the same local day if the app was stopped at the
                # exact scheduled minute. Never backfill older days.
                if local_now.strftime("%H:%M") < scheduled_clock:
                    continue
                if str(item.get("last_run_date") or "") == today:
                    continue
                result = self.start(
                    user_id=str(item.get("user_id") or "default_user"),
                    run_date=today,
                    per_track=2,
                    mailto=str(item.get("mailto") or ""),
                )
                with self._lock:
                    current = self._schedules.get(key) or {}
                    current.update({"last_run_date": today, "last_task_id": str(result.get("task_id") or ""), "last_error": ""})
                    self._persist_schedules_locked()
            except Exception as exc:
                with self._lock:
                    current = self._schedules.get(key) or {}
                    current.update({"last_error": str(exc), "updated_at": self._now()})
                    self._persist_schedules_locked()

    def _run(self, task_id: str, mailto: str) -> None:
        started = time.monotonic()
        if callable(getattr(self.llm, "begin_usage", None)):
            self.llm.begin_usage()
        try:
            task = self._task(task_id)
            per_track = int(task.get("papers_per_track") or 2)
            expected_count = per_track * len(TRACK_LABELS)
            cancel_event = self._cancel_events.setdefault(task_id, threading.Event())
            self._raise_if_cancelled(cancel_event)
            retry_of = str(task.get("retry_of") or "")
            discovery_message = "正在复用已有任务已下载的论文" if retry_of else "正在检索并下载开放获取论文"
            self._update(task_id, status="running", stage="discovery", progress=5, started_at=self._now(), message=discovery_message)
            run_dir = Path(task["run_dir"])
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            catalog = self._catalog_dir()
            fetch_script = catalog / "scripts" / "fetch_papers.py"
            build_script = catalog / "scripts" / "build_digest_docx.py"
            renderer_sha256 = self._sha256_file(build_script)
            manifest_path = run_dir / "manifest.json"
            manifest = self._load_retry_manifest(task, expected_count)
            if manifest is not None:
                self._write_json(manifest_path, manifest)
            else:
                fetch_command = [
                    sys.executable,
                    str(fetch_script),
                    "--run-dir",
                    str(run_dir),
                    "--history-root",
                    str(self._user_root(str(task.get("user_id") or "default_user"))),
                    "--date",
                    task["date"],
                    "--per-track",
                    str(per_track),
                ]
                if mailto:
                    fetch_command.extend(["--mailto", mailto])
                openalex_key = str(os.environ.get("OPENALEX_API_KEY") or os.environ.get("AGI_OPENALEX_API_KEY") or "").strip()
                semantic_key = str(os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or os.environ.get("AGI_SEMANTIC_SCHOLAR_API_KEY") or "").strip()
                if openalex_key:
                    fetch_command.extend(["--openalex-api-key", openalex_key])
                if semantic_key:
                    fetch_command.extend(["--semantic-scholar-api-key", semantic_key])
                fetch_command.extend(["--max-download-mb", str(max(1, int(os.environ.get("AGI_PAPER_MAX_PDF_MB") or 40)))])
                fetch = self._execute_command(
                    fetch_command,
                    cwd=str(self.app_root),
                    timeout=420,
                    cancel_event=cancel_event,
                    heartbeat=lambda: self._heartbeat(task_id),
                )
                self._raise_if_cancelled(cancel_event)
                if not manifest_path.exists():
                    raise RuntimeError(f"论文清单未生成：{self._command_error(fetch)}")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            papers = list(manifest.get("papers") or [])
            track_counts = {
                track: sum(1 for item in papers if item.get("track") == track)
                for track in TRACK_LABELS
            }
            discovery_progress = min(45, 5 + int(len(papers) / max(1, expected_count) * 40))
            discovery_message = (
                f"已取得 {len(papers)}/{expected_count} 篇合法开放 PDF："
                f"非成像光学 {track_counts['non-imaging-optics']}/{per_track}，"
                f"Agent {track_counts['ai-agent']}/{per_track}"
            )
            self._update(
                task_id,
                progress=discovery_progress,
                source_status=dict(manifest.get("source_status") or {}),
                source_candidate_counts=dict(manifest.get("source_candidate_counts") or {}),
                discovery_funnel=dict(manifest.get("discovery_funnel") or {}),
                deduplication=dict(manifest.get("deduplication") or {}),
                track_counts=track_counts,
                discovery_errors=list(manifest.get("errors") or [])[-20:],
                message=discovery_message,
            )
            if not manifest.get("complete") or len(papers) != expected_count:
                raise RuntimeError(
                    f"{discovery_message}；请查看来源状态和 manifest.json。"
                )

            self._update(task_id, stage="analysis", progress=45, message=f"{expected_count} 篇 PDF 已下载，正在阅读全文并提取创新点与实验结果")
            analyzed = []
            task_warnings: list[str] = []
            for index, paper in enumerate(papers, start=1):
                self._raise_if_cancelled(cancel_event)
                title = str(paper.get("title") or "未命名论文")
                self._update(
                    task_id,
                    stage="analysis",
                    progress=45 + int((index - 1) / expected_count * 40),
                    message=f"正在分析第 {index}/{expected_count} 篇：《{title}》",
                )
                try:
                    paper_analysis = self._call_with_heartbeat(
                        task_id,
                        lambda: self._analyze_paper(
                            paper,
                            cache_root=self._user_root(str(task.get("user_id") or "default_user")) / "cache" / "analysis",
                        ),
                    )
                except Exception as exc:
                    raise RuntimeError(f"论文《{title}》分析失败：{exc}") from exc
                analyzed.append(paper_analysis)
                task_warnings.extend(
                    f"《{paper_analysis.get('title') or '未命名论文'}》：{warning}"
                    for warning in (paper_analysis.get("analysis_warnings") or [])
                )
                analysis_progress = 45 + int(index / expected_count * 40)
                progress_message = f"已完成 {index}/{expected_count} 篇论文分析"
                if paper_analysis.get("analysis_warnings"):
                    progress_message += f"（{len(paper_analysis['analysis_warnings'])} 个证据块待人工核验）"
                self._update(task_id, stage="analysis", progress=analysis_progress, message=progress_message)

            retrieved_at = self._now()
            digest = {
                "date": task["date"],
                "title": "非成像光学与 Agent 论文前沿日报",
                "retrieved_at": retrieved_at,
                "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
                "report_renderer_version": REPORT_RENDERER_VERSION,
                "report_renderer_sha256": renderer_sha256,
                "selection_note": f"每个领域 {per_track} 篇，共 {expected_count} 篇；仅使用合法开放获取全文。",
                "cross_domain_observations": "两个领域共同关注可验证性能、系统边界与复现实验；不同指标定义不可直接横向换算。",
                "papers": analyzed,
            }
            analysis_path = run_dir / "analysis.json"
            digest_path = run_dir / "digest.json"
            self._write_json(analysis_path, {
                "date": task["date"],
                "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
                "papers": analyzed,
            })
            self._write_json(digest_path, digest)

            self._update(task_id, stage="report", progress=90, message="正在生成带结果表与图片位的 Word 日报")
            report_path = run_dir / f"星槎_论文前沿日报_{task['date']}.docx"
            built = self._execute_command(
                [sys.executable, str(build_script), str(digest_path), str(report_path)],
                cwd=str(self.app_root),
                timeout=180,
                cancel_event=cancel_event,
                heartbeat=lambda: self._heartbeat(task_id),
            )
            self._raise_if_cancelled(cancel_event)
            if built.returncode != 0 or not report_path.exists() or report_path.stat().st_size <= 0:
                raise RuntimeError(f"Word 日报生成失败：{self._command_error(built)}")
            report_audit = self._audit_word_report(report_path)
            if not report_audit["ok"]:
                raise RuntimeError(f"Word 日报格式验收失败：{'；'.join(report_audit['errors'])}")
            artifacts = {
                "pdfs": [str(Path(item["pdf_path"]).resolve()) for item in papers],
                "manifest": str(manifest_path),
                "analysis": str(analysis_path),
                "digest": str(digest_path),
                "report": str(report_path),
            }
            self._record_task_usage(task_id)
            self._update(
                task_id,
                status="completed",
                stage="completed",
                progress=100,
                finished_at=self._now(),
                artifacts=artifacts,
                analysis_schema_version=ANALYSIS_SCHEMA_VERSION,
                report_renderer_version=REPORT_RENDERER_VERSION,
                report_renderer_sha256=renderer_sha256,
                report_sha256=self._sha256_file(report_path),
                report_audit=report_audit,
                warnings=task_warnings,
                duration_ms=int((time.monotonic() - started) * 1000),
                message=f"{expected_count} 篇论文和 Word 日报已生成",
            )
        except InterruptedError as exc:
            self._record_task_usage(task_id)
            partial = self._collect_partial_artifacts(task_id)
            partial_count = int(partial.get("downloaded_papers") or 0)
            partial_message = (
                f"，已保留 {partial_count} 篇合法 PDF 和可用中间产物"
                if partial_count else "，未生成可下载论文"
            )
            self._update(
                task_id,
                success=False,
                status="cancelled",
                stage="cancelled",
                finished_at=self._now(),
                error=str(exc),
                artifacts=dict(partial.get("artifacts") or {}),
                partial_result=partial,
                duration_ms=int((time.monotonic() - started) * 1000),
                message=f"论文日报任务已取消{partial_message}",
            )
        except Exception as exc:
            self._record_task_usage(task_id)
            current = self._task(task_id)
            failed_stage = str(current.get("stage") or "unknown")
            failure = self._failure_summary(exc, stage=failed_stage)
            partial = self._collect_partial_artifacts(task_id)
            partial_count = int(partial.get("downloaded_papers") or 0)
            partial_message = (
                f"；已保留 {partial_count} 篇合法 PDF，可从产物工作区下载后重试"
                if partial_count else "；当前没有可下载的论文产物"
            )
            self._update(
                task_id,
                success=False,
                status="failed",
                stage="failed",
                finished_at=self._now(),
                error=str(exc),
                failure=failure,
                artifacts=dict(partial.get("artifacts") or {}),
                partial_result=partial,
                duration_ms=int((time.monotonic() - started) * 1000),
                message=f"{failure['message']}{partial_message}",
            )

    def _record_task_usage(self, task_id: str) -> None:
        reader = getattr(self.llm, "current_usage", None)
        if not callable(reader):
            return
        usage = dict(reader() or {})
        self._update(task_id, usage=usage)
        if callable(self.usage_recorder):
            task = self._task(task_id)
            self.usage_recorder(
                str(task.get("user_id") or "default_user"), "paper_daily",
                input_tokens=int(usage.get("input_tokens") or 0), output_tokens=int(usage.get("output_tokens") or 0),
                cost=float(usage.get("estimated_cost") or 0.0), metadata={"task_id": task_id, "date": task.get("date")},
            )

    @staticmethod
    def _raise_if_cancelled(cancel_event: threading.Event) -> None:
        if cancel_event.is_set():
            raise InterruptedError("用户已取消论文日报任务")

    @classmethod
    def _execute_command(
        cls,
        command: list[str],
        *,
        cwd: str,
        timeout: int,
        cancel_event: threading.Event,
        heartbeat: Optional[Callable[[], None]] = None,
        heartbeat_interval: float = 15.0,
    ) -> subprocess.CompletedProcess[str]:
        process = subprocess.Popen(command, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        started = time.monotonic()
        heartbeat_interval = max(0.1, float(heartbeat_interval or 15.0))
        next_heartbeat = started
        while process.poll() is None:
            now = time.monotonic()
            if heartbeat is not None and now >= next_heartbeat:
                try:
                    heartbeat()
                except Exception:
                    pass
                next_heartbeat = now + heartbeat_interval
            if cancel_event.wait(0.25):
                process.terminate()
                try:
                    stdout, stderr = process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate()
                raise InterruptedError("用户已取消论文日报任务")
            if time.monotonic() - started > timeout:
                process.kill()
                stdout, stderr = process.communicate()
                return subprocess.CompletedProcess(command, 124, stdout, stderr or f"timeout after {timeout}s")
        stdout, stderr = process.communicate()
        return subprocess.CompletedProcess(command, int(process.returncode or 0), stdout, stderr)

    def _heartbeat(self, task_id: str) -> None:
        self._update(task_id, heartbeat_at=self._now())

    def _call_with_heartbeat(
        self,
        task_id: str,
        callback: Callable[[], Any],
        *,
        heartbeat_interval: Optional[float] = None,
    ) -> Any:
        raw_interval = (
            heartbeat_interval
            if heartbeat_interval is not None
            else os.environ.get("AGI_PAPER_HEARTBEAT_SECONDS") or 15
        )
        try:
            interval = float(raw_interval)
        except (TypeError, ValueError):
            interval = 15.0
        interval = max(0.1, min(interval, 60.0))
        stopped = threading.Event()

        def pulse() -> None:
            while not stopped.wait(interval):
                self._heartbeat(task_id)

        thread = threading.Thread(target=pulse, name=f"paper-heartbeat-{task_id[-8:]}", daemon=True)
        thread.start()
        try:
            return callback()
        finally:
            stopped.set()
            thread.join(timeout=1)

    def _collect_partial_artifacts(self, task_id: str) -> Dict[str, Any]:
        task = self._task(task_id)
        expected = int(task.get("paper_count") or 0)
        run_dir = Path(str(task.get("run_dir") or "")).expanduser().resolve()
        output_root = self.output_root.resolve()
        empty = {
            "available": False,
            "downloaded_papers": 0,
            "expected_papers": expected,
            "artifacts": {},
        }
        if run_dir != output_root and output_root not in run_dir.parents:
            return empty

        artifacts: Dict[str, Any] = {}
        manifest_path = run_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = None
        manifest_data = manifest if isinstance(manifest, dict) else {}
        if manifest_data:
            artifacts["manifest"] = str(manifest_path)

        pdfs = []
        for item in manifest_data.get("papers") or []:
            if not isinstance(item, dict):
                continue
            path = Path(str(item.get("pdf_path") or "")).expanduser().resolve()
            if path != run_dir and run_dir not in path.parents:
                continue
            if self._valid_pdf(path) and str(path) not in pdfs:
                pdfs.append(str(path))
        if pdfs:
            artifacts["pdfs"] = pdfs

        for key, filename in (("analysis", "analysis.json"), ("digest", "digest.json")):
            path = run_dir / filename
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(value, (dict, list)):
                artifacts[key] = str(path)

        return {
            "available": bool(artifacts),
            "downloaded_papers": len(pdfs),
            "expected_papers": expected,
            "artifacts": artifacts,
        }

    @staticmethod
    def _failure_summary(exc: Exception, *, stage: str) -> Dict[str, Any]:
        text = str(exc or "").strip()
        lowered = text.lower()
        current_stage = str(stage or "unknown")
        if any(token in lowered for token in ("timeout", "timed out", "超时")):
            code = "timeout"
            message = "论文任务等待外部服务超时"
        elif current_stage == "discovery":
            code = "source_unavailable"
            message = "开放论文来源不足或下载失败"
        elif current_stage == "analysis":
            code = "analysis_failed"
            message = "论文正文解析或模型分析失败"
        elif current_stage == "report":
            code = "report_failed"
            message = "Word 日报生成或格式验收失败"
        else:
            code = "runtime_failed"
            message = "论文日报执行失败"
        return {
            "code": code,
            "stage": current_stage,
            "recoverable": True,
            "message": message,
        }

    def _analyze_paper(self, paper: Dict[str, Any], *, cache_root: Optional[Path] = None) -> Dict[str, Any]:
        pdf_path = Path(str(paper.get("pdf_path") or "")).resolve()
        sha256 = str(paper.get("sha256") or "").strip().lower()
        cache_path = cache_root / f"{sha256}.json" if cache_root is not None and sha256 else None
        if cache_path is not None and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if (
                    isinstance(cached, dict)
                    and str(cached.get("sha256") or "").lower() == sha256
                    and str(cached.get("analysis_schema_version") or "") == str(ANALYSIS_SCHEMA_VERSION)
                ):
                    cached["pdf_path"] = str(pdf_path)
                    cached["analysis_cache_hit"] = True
                    return cached
            except (OSError, json.JSONDecodeError):
                pass
        header = b""
        if pdf_path.is_file():
            with pdf_path.open("rb") as handle:
                header = handle.read(4)
        if header != b"%PDF":
            raise RuntimeError(f"PDF 无效：{pdf_path}")
        page_texts, extraction = self._extract_document(pdf_path)
        full_text = "\n\n".join(text for text in page_texts if text)
        if not full_text:
            raise RuntimeError(f"PDF 无法提取正文：{pdf_path.name}")
        chunks = self._page_chunks(page_texts)
        chunk_analyses = []
        analysis_warnings: list[str] = []
        for chunk_index, evidence_text in enumerate(chunks, start=1):
            chunk_cache = (
                cache_root / "chunks-v3" / f"{sha256}.chunk-{chunk_index}-of-{len(chunks)}.json"
                if cache_root is not None and sha256 else None
            )
            cached_chunk = self._load_cached_json(chunk_cache)
            if cached_chunk is not None:
                chunk_analyses.append(cached_chunk)
                continue
            prompt = f"""请分析下面的学术论文全文证据块（{chunk_index}/{len(chunks)}），并只输出一个 JSON 对象。
不得猜测；未出现的内容写“未报告”。实验结果必须保留指标、数值、单位、基线、变化方向和页码/表格/图片位置。
不要逐字复制受版权保护的完整摘要，只做忠实中文转述。

元数据：
{json.dumps(paper, ensure_ascii=False)}

JSON 字段：
{{
  "one_liner":"一句话结论",
  "overview_zh":"中文概括",
  "abstract_zh":"摘要中文转述",
  "why_read":"为什么值得读：最值得关注的图、方法或结论，以及适合哪类读者，120-240字",
  "innovations":["3-5项创新"],
  "method":"方法",
  "data_setup":"数据与实验设置",
  "baselines":["基线"],
  "limitations":["局限"],
  "reproducibility":"代码、数据或复现信息",
  "results":[{{"metric":"", "value":"", "baseline":"", "delta":"", "higher_is_better":true, "evidence_location":"p. X, Table/Figure Y", "evidence_quote":"支持数值的最短原文片段"}}]
}}

带页码的全文证据块：
{evidence_text}
"""
            try:
                chunk_analysis = self._request_analysis_json(
                    prompt,
                    "你是严谨的科研论文审阅助手。只根据提供的论文全文证据输出合法 JSON。",
                    max_completion_tokens=8192,
                )
            except Exception as exc:
                warning = (
                    f"第 {chunk_index}/{len(chunks)} 个证据块未生成合法 JSON，"
                    f"已使用未报告降级结果；{self._analysis_error_summary(exc)}"
                )
                chunk_analysis = self._fallback_chunk_analysis(warning)
                analysis_warnings.append(warning)
            chunk_analyses.append(chunk_analysis)
            if chunk_cache is not None and not chunk_analysis.get("analysis_warning"):
                self._write_json(chunk_cache, chunk_analysis)
        analysis = self._merge_chunk_analyses(paper, chunk_analyses)
        if analysis_warnings:
            analysis["analysis_warnings"] = analysis_warnings
        results = analysis.get("results") if isinstance(analysis.get("results"), list) else []
        if not results:
            results = [{
                "metric": "未报告",
                "value": "未报告",
                "baseline": "未报告",
                "delta": "未报告",
                "higher_is_better": True,
                "evidence_location": "未报告",
                "evidence_quote": "",
            }]
        results = self._verify_results(results, page_texts)
        figure_path, figure_caption, figure_source, figure_unavailable_reason = self._select_paper_figure(
            pdf_path,
            results,
            license_text=str(paper.get("license") or ""),
        )
        result = {
            "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
            "track": TRACK_LABELS.get(str(paper.get("track") or ""), str(paper.get("track") or "未报告")),
            "title": str(paper.get("title") or "未报告"),
            "authors": list(paper.get("authors") or []),
            "venue": str(paper.get("venue") or "未报告"),
            "published": str(paper.get("published") or "未报告"),
            "doi": str(paper.get("doi") or ""),
            "arxiv_id": str(paper.get("arxiv_id") or ""),
            "landing_url": str(paper.get("landing_url") or paper.get("pdf_url") or ""),
            "pdf_path": str(pdf_path),
            "sha256": str(paper.get("sha256") or ""),
            "license": str(paper.get("license") or ""),
            "provider": str(paper.get("provider") or ""),
            "selection_score": paper.get("selection_score"),
            "selection_reasons": list(paper.get("selection_reasons") or []),
            "extraction": extraction,
            "one_liner": self._text_or_missing(analysis.get("one_liner")),
            "overview_zh": self._text_or_missing(analysis.get("overview_zh")),
            "abstract_original": str(paper.get("abstract_original") or ""),
            "abstract_zh": self._text_or_missing(analysis.get("abstract_zh")),
            "why_read": self._text_or_missing(analysis.get("why_read")),
            "innovations": self._list_or_missing(analysis.get("innovations")),
            "method": self._text_or_missing(analysis.get("method")),
            "data_setup": self._text_or_missing(analysis.get("data_setup")),
            "baselines": self._list_or_missing(analysis.get("baselines")),
            "limitations": self._list_or_missing(analysis.get("limitations")),
            "reproducibility": self._text_or_missing(analysis.get("reproducibility")),
            "results": results,
            "figure_path": figure_path,
            "figure_caption": figure_caption,
            "figure_source": figure_source,
            "figure_unavailable_reason": figure_unavailable_reason,
            "analysis_warnings": list(analysis.get("analysis_warnings") or []),
            "analysis_cache_hit": False,
        }
        # Do not cache a degraded full-paper result. A later retry should be
        # able to call the failed block again while reusing successful blocks.
        if cache_path is not None and not result["analysis_warnings"]:
            self._write_json(cache_path, result)
        return result

    @staticmethod
    def _fallback_chunk_analysis(warning: str) -> Dict[str, Any]:
        """Keep a report usable without inventing facts after JSON failure."""
        return {
            "one_liner": "未报告",
            "overview_zh": "该证据块的结构化分析未生成，需人工核验原文。",
            "abstract_zh": "未报告",
            "why_read": "未报告",
            "innovations": ["未报告"],
            "method": "未报告",
            "data_setup": "未报告",
            "baselines": ["未报告"],
            "limitations": ["未报告"],
            "reproducibility": "未报告",
            "results": [],
            "analysis_warning": warning,
        }

    @staticmethod
    def _analysis_error_summary(exc: Exception) -> str:
        detail = str(exc).strip().replace("\n", " ")
        if isinstance(exc, AnalysisJSONError):
            detail = (
                f"{detail}; raw_chars={exc.raw_chars}; "
                f"raw_sha256={exc.raw_sha256[:16]}"
            )
        if len(detail) > 240:
            detail = detail[:237] + "..."
        return detail or type(exc).__name__

    def _user_lock(self, user_id: str) -> threading.Lock:
        key = self._owner_hash(user_id)
        with self._lock:
            return self._user_locks.setdefault(key, threading.Lock())

    def _run_for_user(self, task_id: str, mailto: str) -> None:
        task = self._task(task_id)
        with self._user_lock(str(task.get("user_id") or "default_user")):
            self._run(task_id, mailto)

    def _extract_document(self, pdf_path: Path) -> tuple[list[str], Dict[str, Any]]:
        reader = PdfReader(str(pdf_path))
        page_texts: list[str] = []
        ocr_pages: list[int] = []
        table_count = 0
        table_pages: list[int] = []
        tables_by_page = self._extract_page_tables(pdf_path)
        for page_index, page in enumerate(reader.pages):
            text = str(page.extract_text() or "").strip()
            if len(re.sub(r"\s+", "", text)) < 40:
                ocr_text = self._ocr_page(pdf_path, page_index)
                if ocr_text:
                    text = ocr_text.strip()
                    ocr_pages.append(page_index + 1)
            page_tables = tables_by_page[page_index] if page_index < len(tables_by_page) else []
            if page_tables:
                rendered_tables = []
                for table_index, table in enumerate(page_tables, start=1):
                    rows = [" | ".join(str(cell or "").strip() for cell in row) for row in table if isinstance(row, list)]
                    if rows:
                        rendered_tables.append(f"[Table {table_index}]\n" + "\n".join(rows))
                        table_count += 1
                if rendered_tables:
                    text = (text + "\n\n" + "\n\n".join(rendered_tables)).strip()
                    table_pages.append(page_index + 1)
            page_texts.append(text)
        diagnostics = {
            "engine": "pypdf + pdfplumber + OCR fallback",
            "page_count": len(page_texts),
            "ocr_pages": ocr_pages,
            "table_pages": table_pages,
            "table_count": table_count,
            "ocr_available": self._ocr_available(),
        }
        return page_texts, diagnostics

    @staticmethod
    def _extract_page_tables(pdf_path: Path) -> list[list[list[list[Any]]]]:
        try:
            import pdfplumber

            with pdfplumber.open(str(pdf_path)) as document:
                return [[table for table in (page.extract_tables() or []) if table] for page in document.pages]
        except Exception:
            return []

    @staticmethod
    def _ocr_available() -> bool:
        try:
            import pytesseract

            return bool(pytesseract.get_tesseract_version())
        except Exception:
            return False

    @staticmethod
    def _ocr_page(pdf_path: Path, page_index: int) -> str:
        try:
            import fitz
            import pytesseract
            from PIL import Image

            document = fitz.open(str(pdf_path))
            try:
                page = document.load_page(page_index)
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2), alpha=False)
                image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                return str(pytesseract.image_to_string(image, lang=os.environ.get("AGI_OCR_LANG", "eng")) or "")
            finally:
                document.close()
        except Exception:
            return ""

    @staticmethod
    def _page_chunks(page_texts: list[str], max_chars: int = 52000) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_chars = 0
        for page_number, text in enumerate(page_texts, start=1):
            block = f"\n\n--- Page {page_number} ---\n{text.strip()}"
            if current and current_chars + len(block) > max_chars:
                chunks.append("".join(current).strip())
                current = []
                current_chars = 0
            current.append(block)
            current_chars += len(block)
        if current:
            chunks.append("".join(current).strip())
        return chunks or [""]

    def _merge_chunk_analyses(self, paper: Dict[str, Any], analyses: list[Dict[str, Any]]) -> Dict[str, Any]:
        if len(analyses) == 1:
            return analyses[0]
        prompt = f"""合并下面同一篇论文的分块分析，只输出一个 JSON 对象。
去重但不丢失实验数值；保留每个 results 的 evidence_location 和 evidence_quote；不得添加分块中没有的事实。
需要输出字段：one_liner, overview_zh, abstract_zh, why_read, innovations, method, data_setup, baselines, limitations, reproducibility, results。
严格控制长度：one_liner 120 字内；overview_zh 和 abstract_zh 各 500 字内；innovations 最多 5 项；
why_read 120-240 字，必须说明最值得关注的图、方法或结论以及适合的读者；
baselines 最多 6 项；limitations 最多 5 项；results 最多 10 项；每个 evidence_quote 最多 160 字。
论文元数据：{json.dumps({"title": paper.get("title"), "authors": paper.get("authors")}, ensure_ascii=False)}
分块分析：{json.dumps(analyses, ensure_ascii=False)}
"""
        try:
            return self._request_analysis_json(
                prompt,
                "你是科研证据整理器，只输出合法 JSON，不得修改或猜测实验数字。",
                max_completion_tokens=8192,
            )
        except Exception:
            return self._merge_chunk_analyses_locally(analyses)

    @classmethod
    def _merge_chunk_analyses_locally(cls, analyses: list[Dict[str, Any]]) -> Dict[str, Any]:
        def texts(key: str, limit: int) -> str:
            values = []
            for item in analyses:
                value = str(item.get(key) or "").strip()
                if value and value != "未报告" and value not in values:
                    values.append(value)
            merged = "\n".join(values) or "未报告"
            return merged[:limit]

        def list_values(key: str, limit: int) -> list[str]:
            values = []
            for item in analyses:
                raw = item.get(key)
                candidates = raw if isinstance(raw, list) else [raw]
                for value in candidates:
                    text = str(value or "").strip()
                    if text and text != "未报告" and text not in values:
                        values.append(text[:240])
                    if len(values) >= limit:
                        return values
            return values or ["未报告"]

        results = []
        signatures = set()
        for analysis in analyses:
            for raw in analysis.get("results") or []:
                if not isinstance(raw, dict):
                    continue
                item = dict(raw)
                item["evidence_quote"] = str(item.get("evidence_quote") or "")[:160]
                signature = (
                    str(item.get("metric") or ""),
                    str(item.get("value") or ""),
                    str(item.get("evidence_location") or ""),
                )
                if signature in signatures:
                    continue
                signatures.add(signature)
                results.append(item)
                if len(results) >= 10:
                    break
            if len(results) >= 10:
                break
        return {
            "one_liner": texts("one_liner", 120),
            "overview_zh": texts("overview_zh", 500),
            "abstract_zh": texts("abstract_zh", 500),
            "why_read": texts("why_read", 240),
            "innovations": list_values("innovations", 5),
            "method": texts("method", 1000),
            "data_setup": texts("data_setup", 800),
            "baselines": list_values("baselines", 6),
            "limitations": list_values("limitations", 5),
            "reproducibility": texts("reproducibility", 600),
            "results": results,
            "merge_fallback": "deterministic_local",
        }

    def _request_analysis_json(
        self,
        prompt: str,
        system_prompt: str,
        attempts: int = 2,
        max_completion_tokens: int = 4096,
    ) -> Dict[str, Any]:
        last_error: Optional[Exception] = None
        error_types: list[str] = []
        error_details: list[str] = []
        for attempt in range(max(1, int(attempts or 1))):
            try:
                if callable(getattr(type(self.llm), "chat_json", None)):
                    raw = self.llm.chat_json(
                        [Message(role="user", content=prompt)],
                        system_prompt=system_prompt,
                        max_completion_tokens=max_completion_tokens,
                    )
                else:
                    raw = self.llm.chat(
                        [Message(role="user", content=prompt)],
                        system_prompt=system_prompt,
                    )
                return self._parse_json_object(raw)
            except Exception as exc:
                last_error = exc
                error_types.append(type(exc).__name__)
                error_details.append(self._analysis_error_summary(exc))
                if attempt + 1 < attempts:
                    prompt = "上一次输出不是合法 JSON。严格只输出 JSON 对象，不要 Markdown、解释或思考过程。\n\n" + prompt
        details = ", ".join(error_types) or "unknown"
        raise RuntimeError(
            f"模型未返回可解析的论文分析 JSON；已尝试 {max(1, int(attempts or 1))} 次；"
            f"错误类型：{details}；诊断：{' | '.join(error_details)}"
        ) from last_error

    @staticmethod
    def _load_cached_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
        if path is None or not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return value if isinstance(value, dict) else None

    def _load_retry_manifest(self, task: Dict[str, Any], expected_count: int) -> Optional[Dict[str, Any]]:
        retry_of = str(task.get("retry_of") or "")
        if not retry_of:
            return None
        with self._lock:
            source = dict(self._tasks.get(retry_of) or {})
        if not source or source.get("user_id") != task.get("user_id"):
            return None
        manifest = self._retry_manifest_from_task(source, expected_count)
        if manifest is None:
            manifest = self._partial_retry_manifest_from_task(source, task, expected_count)
        if manifest is None:
            return None
        reused = dict(manifest)
        reused["retry_of"] = retry_of
        reused["reused_downloads"] = True
        return reused

    def _partial_retry_manifest_from_task(
        self,
        source: Dict[str, Any],
        target_task: Dict[str, Any],
        expected_count: int,
    ) -> Optional[Dict[str, Any]]:
        source_path = Path(str(source.get("run_dir") or "")).expanduser().resolve() / "manifest.json"
        try:
            manifest = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        raw_papers = [item for item in (manifest.get("papers") or []) if isinstance(item, dict)]
        if not raw_papers or len(raw_papers) >= expected_count:
            return None
        per_track = int(target_task.get("papers_per_track") or 2)
        target_run_dir = Path(str(target_task.get("run_dir") or "")).expanduser().resolve()
        copied: list[Dict[str, Any]] = []
        counts = {track: 0 for track in TRACK_LABELS}
        for raw in raw_papers:
            track = str(raw.get("track") or "")
            if track not in counts or counts[track] >= per_track:
                continue
            source_pdf = Path(str(raw.get("pdf_path") or "")).expanduser().resolve()
            if not self._valid_pdf(source_pdf):
                continue
            sha256 = str(raw.get("sha256") or "").strip().lower() or self._sha256_file(source_pdf)
            if sha256 != self._sha256_file(source_pdf):
                continue
            target_dir = target_run_dir / track
            target_dir.mkdir(parents=True, exist_ok=True)
            target_pdf = target_dir / f"{sha256}.pdf"
            if not target_pdf.exists():
                try:
                    os.link(source_pdf, target_pdf)
                except OSError:
                    shutil.copy2(source_pdf, target_pdf)
            item = dict(raw)
            item.update({"pdf_path": str(target_pdf), "sha256": sha256, "reused_existing": True})
            copied.append(item)
            counts[track] += 1
        if not copied:
            return None
        reused = dict(manifest)
        reused.update({
            "papers": copied,
            "complete": False,
            "partial_retry": True,
            "partial_reused_count": len(copied),
        })
        return reused

    def _has_partial_retry_manifest(self, source: Dict[str, Any]) -> bool:
        path = Path(str(source.get("run_dir") or "")).expanduser().resolve() / "manifest.json"
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return any(
            isinstance(item, dict)
            and self._valid_pdf(Path(str(item.get("pdf_path") or "")).expanduser().resolve())
            for item in (manifest.get("papers") or [])
        )

    def _retry_manifest_from_task(self, source: Dict[str, Any], expected_count: int) -> Optional[Dict[str, Any]]:
        path = Path(str(source.get("run_dir") or "")).expanduser().resolve() / "manifest.json"
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        papers = list(manifest.get("papers") or [])
        if not manifest.get("complete") or len(papers) != expected_count:
            return None
        if not all(self._valid_pdf(Path(str(item.get("pdf_path") or "")).expanduser().resolve()) for item in papers):
            return None
        return dict(manifest)

    @staticmethod
    def _numeric_tokens(value: Any) -> list[str]:
        return [token.replace(",", "") for token in re.findall(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", str(value or ""))]

    @staticmethod
    def _evidence_terms(value: Any) -> list[str]:
        text = str(value or "").lower()
        english = re.findall(r"[a-z][a-z0-9_-]{2,}", text)
        chinese = re.findall(r"[\u4e00-\u9fff]{2,8}", text)
        ignored = {"table", "figure", "result", "results", "reported", "未报告"}
        return [term for term in dict.fromkeys(english + chinese) if term not in ignored]

    @staticmethod
    def _numeric_token_present(token: str, normalized_text: str) -> bool:
        return bool(re.search(rf"(?<![\d.]){re.escape(token)}(?![\d.])", normalized_text))

    @classmethod
    def _verify_results(cls, results: list[Any], page_texts: list[str]) -> list[Dict[str, Any]]:
        verified: list[Dict[str, Any]] = []
        for raw in results:
            item = dict(raw) if isinstance(raw, dict) else {}
            value_tokens = cls._numeric_tokens(item.get("value"))
            location = str(item.get("evidence_location") or "")
            page_matches = [int(value) for value in re.findall(r"(?:p(?:age)?\.?|\u7b2c)\s*(\d+)", location, flags=re.I)]
            requested = [page for page in page_matches if 1 <= page <= len(page_texts)]
            candidates = requested + [page for page in range(1, len(page_texts) + 1) if page not in requested]
            matched_page = 0
            excerpt = ""
            match_details = {"metric": False, "value": False, "baseline": False, "context": False}
            metric_terms = cls._evidence_terms(item.get("metric"))
            baseline_tokens = cls._numeric_tokens(item.get("baseline"))
            baseline_missing = str(item.get("baseline") or "").strip() in {"", "未报告", "N/A", "n/a"}
            quote_terms = cls._evidence_terms(item.get("evidence_quote"))[:8]
            for page_number in candidates:
                text = str(page_texts[page_number - 1] or "")
                normalized = text.replace(",", "")
                lowered = normalized.lower()
                matched_token = next((token for token in value_tokens if token and cls._numeric_token_present(token, normalized)), "")
                metric_match = not metric_terms or any(term in lowered for term in metric_terms)
                baseline_match = baseline_missing or (
                    bool(baseline_tokens) and all(cls._numeric_token_present(token, normalized) for token in baseline_tokens)
                )
                context_match = not quote_terms or sum(1 for term in quote_terms if term in lowered) >= min(2, len(quote_terms))
                if not (matched_token and metric_match and baseline_match and context_match):
                    continue
                matched_page = page_number
                index = normalized.find(matched_token)
                excerpt = re.sub(r"\s+", " ", normalized[max(0, index - 90):index + len(matched_token) + 110]).strip()
                match_details = {"metric": metric_match, "value": True, "baseline": baseline_match, "context": context_match}
                break
            item["evidence_verified"] = bool(matched_page and value_tokens)
            item["evidence_page"] = matched_page or None
            item["evidence_excerpt"] = excerpt[:260]
            item["verification_matches"] = match_details
            if matched_page and (not location or location == "未报告"):
                item["evidence_location"] = f"p. {matched_page} (数值自动定位)"
            elif not item["evidence_verified"] and str(item.get("value") or "") != "未报告":
                item["evidence_location"] = f"未通过自动核验；模型候选位置：{location or '未报告'}"
            verified.append(item)
        return verified

    @classmethod
    def _number_value(cls, value: Any) -> Optional[float]:
        tokens = cls._numeric_tokens(value)
        try:
            return float(tokens[0]) if tokens else None
        except ValueError:
            return None

    @classmethod
    def _build_result_figure(cls, pdf_path: Path, results: list[Dict[str, Any]]) -> tuple[str, str, str]:
        chart_rows = []
        for result in results:
            if not bool(result.get("evidence_verified")):
                continue
            value = cls._number_value(result.get("value"))
            baseline = cls._number_value(result.get("baseline"))
            if value is not None and baseline is not None:
                chart_rows.append((str(result.get("metric") or "指标")[:28], baseline, value))
        if not chart_rows:
            return "", "", "没有同时包含本文值与基线值且未通过联合证据核验（指标、数值、基线和上下文）的结果，未生成可能误导的图表。"
        try:
            import matplotlib

            # Paper jobs run in a worker thread.  On macOS the default GUI
            # backend tries to create an NSWindow and aborts the whole process.
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            from matplotlib import font_manager

            for font_path in (
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/System/Library/Fonts/STHeiti Medium.ttc",
            ):
                if Path(font_path).is_file():
                    font_manager.fontManager.addfont(font_path)
                    matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
                    break
            matplotlib.rcParams["axes.unicode_minus"] = False

            figure_dir = pdf_path.parent.parent / "figures"
            figure_dir.mkdir(parents=True, exist_ok=True)
            target = figure_dir / f"{pdf_path.stem[:48]}-verified-results.png"
            labels = [row[0] for row in chart_rows[:5]]
            baselines = [row[1] for row in chart_rows[:5]]
            values = [row[2] for row in chart_rows[:5]]
            positions = list(range(len(labels)))
            width = 0.36
            fig, axis = plt.subplots(figsize=(8.2, max(3.2, len(labels) * 0.7 + 1.5)))
            axis.barh([pos - width / 2 for pos in positions], baselines, height=width, label="Baseline", color="#94A3B8")
            axis.barh([pos + width / 2 for pos in positions], values, height=width, label="Paper", color="#0F766E")
            axis.set_yticks(positions, labels=labels)
            axis.set_title("Verified experimental results (redrawn)")
            axis.grid(axis="x", alpha=0.2)
            axis.legend()
            fig.tight_layout()
            fig.savefig(target, dpi=180, bbox_inches="tight")
            plt.close(fig)
            return str(target.resolve()), "基于论文中已自动核验数值重绘的结果对比图（非原文图片）", ""
        except Exception as exc:
            return "", "", f"图表重绘失败：{type(exc).__name__}；实验数值仍保留在结果表中。"

    @staticmethod
    def _license_allows_figure_reuse(license_text: str) -> bool:
        """Return true only for licenses that explicitly permit attributed reuse."""
        normalized = re.sub(r"[\s_]+", "-", str(license_text or "").strip().lower())
        return bool(
            "public-domain" in normalized
            or "cc0" in normalized
            or "creativecommons.org/licenses/by/" in normalized
            or re.search(r"\bcc-?by(?:-|\b)", normalized)
            or "creative-commons-attribution" in normalized
        )

    @classmethod
    def _extract_permitted_key_figure(
        cls,
        pdf_path: Path,
        results: list[Dict[str, Any]],
        *,
        license_text: str,
    ) -> tuple[str, str, str, str]:
        """Capture one complete figure near verified evidence when reuse is lawful.

        Raster image rectangles are preferred.  Vector figures are captured
        together with their matching ``Figure/Fig.`` caption so axes, legends,
        and units remain visible.  No arbitrary centre crop is used.
        """
        if not cls._license_allows_figure_reuse(license_text):
            return "", "", "", "论文许可证未明确允许图片再利用，未复制原图。"
        evidence_page = next(
            (
                int(item.get("evidence_page"))
                for item in results
                if item.get("evidence_verified") and str(item.get("evidence_page") or "").isdigit()
            ),
            0,
        )
        if evidence_page <= 0:
            return "", "", "", "没有通过联合核验的证据页，无法可靠定位原论文关键图。"
        try:
            import fitz

            document = fitz.open(str(pdf_path))
            try:
                if evidence_page > len(document):
                    return "", "", "", f"证据页 p. {evidence_page} 超出 PDF 页数，无法截取关键图。"
                page = document[evidence_page - 1]
                page_rect = page.rect
                candidates: list[tuple[float, Any, str]] = []
                for image in page.get_images(full=True):
                    xref = int(image[0])
                    for rect in page.get_image_rects(xref):
                        area = float(rect.width * rect.height)
                        if rect.width >= page_rect.width * 0.30 and rect.height >= page_rect.height * 0.12:
                            candidates.append((area, rect, "raster"))

                target_label = ""
                if not candidates:
                    caption_blocks = []
                    for block in page.get_text("blocks"):
                        block_text = str(block[4] or "").strip()
                        if re.search(r"\b(?:fig(?:ure)?\.?|图)\s*\d+", block_text, flags=re.IGNORECASE):
                            rect = fitz.Rect(block[:4])
                            caption_blocks.append((rect, block_text))
                    if caption_blocks:
                        caption_rect, target_label = max(caption_blocks, key=lambda item: item[0].y0)
                        clip = fitz.Rect(
                            page_rect.x0 + page_rect.width * 0.04,
                            max(page_rect.y0, caption_rect.y0 - page_rect.height * 0.50),
                            page_rect.x1 - page_rect.width * 0.04,
                            min(page_rect.y1, caption_rect.y1 + 8),
                        )
                        candidates.append((float(clip.width * clip.height), clip, "vector-caption"))
                if not candidates:
                    return "", "", "", f"p. {evidence_page} 未识别到可完整截取的图及图注，避免任意裁剪。"

                _, clip, kind = max(candidates, key=lambda item: item[0])
                padding = 6
                clip = fitz.Rect(
                    max(page_rect.x0, clip.x0 - padding),
                    max(page_rect.y0, clip.y0 - padding),
                    min(page_rect.x1, clip.x1 + padding),
                    min(page_rect.y1, clip.y1 + padding),
                )
                figure_dir = pdf_path.parent.parent / "figures"
                figure_dir.mkdir(parents=True, exist_ok=True)
                target = figure_dir / f"{pdf_path.stem[:48]}-paper-figure-p{evidence_page}.png"
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2), clip=clip, alpha=False)
                pixmap.save(str(target))
                caption_suffix = f"；{target_label[:120]}" if target_label else ""
                caption = f"原论文关键图（p. {evidence_page}{caption_suffix}）"
                source = f"原论文 p. {evidence_page}，按 {license_text.strip()} 许可证截取；类型：{kind}"
                return str(target.resolve()), caption, source, ""
            finally:
                document.close()
        except Exception as exc:
            return "", "", "", f"原论文关键图提取失败：{type(exc).__name__}。"

    @classmethod
    def _select_paper_figure(
        cls,
        pdf_path: Path,
        results: list[Dict[str, Any]],
        *,
        license_text: str,
    ) -> tuple[str, str, str, str]:
        original_path, original_caption, original_source, original_reason = cls._extract_permitted_key_figure(
            pdf_path,
            results,
            license_text=license_text,
        )
        if original_path:
            return original_path, original_caption, original_source, ""
        chart_path, chart_caption, chart_reason = cls._build_result_figure(pdf_path, results)
        if chart_path:
            return (
                chart_path,
                chart_caption,
                "基于论文中已联合核验的实验数值重绘；具体页码与表格位置见结果表",
                "",
            )
        reasons = "；".join(reason for reason in (original_reason, chart_reason) if reason)
        return "", "", "", reasons or "没有可安全生成的关键图。"

    def _require_enabled(self, user_id: str) -> None:
        installed = self.skillhub.installed(user_id=user_id).get("skills") or []
        match = next((item for item in installed if item.get("id") == SKILL_ID), None)
        if not match:
            raise ValueError("请先在 Skill 广场安装论文前沿日报")
        if not bool(match.get("enabled", True)):
            raise ValueError("论文前沿日报已停用，请先启用")

    def _catalog_dir(self) -> Path:
        manifest = self.skillhub.marketplace.get(SKILL_ID)
        path = Path(str(getattr(manifest, "catalog_path", "") or "")).resolve()
        if not path.is_dir() or self.app_root not in path.parents:
            raise RuntimeError("论文日报可信脚本目录无效")
        return path

    def _run_dir(self, user_id: str, run_date: str) -> Path:
        return self._user_root(user_id) / run_date

    def _user_root(self, user_id: str) -> Path:
        return self.output_root / f"user-{self._owner_hash(user_id)}"

    def _task_run_dir(self, user_id: str, run_date: str, task_id: str) -> Path:
        return self._user_root(user_id) / "tasks" / task_id / run_date

    @staticmethod
    def _valid_pdf(path: Path) -> bool:
        try:
            if not path.is_file() or path.stat().st_size < 5:
                return False
            with path.open("rb") as handle:
                return handle.read(4) == b"%PDF"
        except OSError:
            return False

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _completed_task_is_reusable(self, task: Dict[str, Any]) -> bool:
        artifacts = task.get("artifacts") if isinstance(task.get("artifacts"), dict) else {}
        pdfs = [Path(str(value or "")).expanduser().resolve() for value in artifacts.get("pdfs") or []]
        per_track = int(task.get("papers_per_track") or 2)
        expected_count = int(task.get("paper_count") or per_track * len(TRACK_LABELS))
        if (
            per_track not in {1, 2}
            or expected_count != per_track * len(TRACK_LABELS)
            or len(pdfs) != expected_count
            or len({str(path) for path in pdfs}) != expected_count
            or not all(self._valid_pdf(path) for path in pdfs)
        ):
            return False
        for key in ("manifest", "analysis", "digest", "report"):
            path = Path(str(artifacts.get(key) or "")).expanduser().resolve()
            if not path.is_file() or path.stat().st_size <= 0:
                return False
        try:
            manifest = json.loads(Path(str(artifacts["manifest"])).read_text(encoding="utf-8"))
            analysis = json.loads(Path(str(artifacts["analysis"])).read_text(encoding="utf-8"))
            digest = json.loads(Path(str(artifacts["digest"])).read_text(encoding="utf-8"))
            renderer_sha256 = self._sha256_file(self._catalog_dir() / "scripts" / "build_digest_docx.py")
        except (OSError, json.JSONDecodeError, KeyError, RuntimeError):
            return False
        papers = list(manifest.get("papers") or [])
        manifest_paths = {Path(str(paper.get("pdf_path") or "")).expanduser().resolve() for paper in papers}
        if manifest_paths != set(pdfs):
            return False
        for paper in papers:
            path = Path(str(paper.get("pdf_path") or "")).expanduser().resolve()
            recorded_sha256 = str(paper.get("sha256") or "").strip().lower()
            if recorded_sha256 and self._sha256_file(path) != recorded_sha256:
                return False
            validation = paper.get("pdf_validation") if isinstance(paper.get("pdf_validation"), dict) else {}
            if validation and (
                not bool(validation.get("valid"))
                or int(validation.get("page_count") or 0) < 1
                or not str(validation.get("parser") or "").strip()
            ):
                return False
        counts = {
            track: sum(1 for paper in papers if str(paper.get("track") or "") == track)
            for track in TRACK_LABELS
        }
        analyzed = list(analysis.get("papers") or [])
        digested = list(digest.get("papers") or [])
        report_path = Path(str(artifacts["report"])).expanduser().resolve()
        recorded_report_sha = str(task.get("report_sha256") or "").strip().lower()
        return bool(
            manifest.get("complete")
            and len(papers) == expected_count
            and all(counts[track] == per_track for track in TRACK_LABELS)
            and int(analysis.get("analysis_schema_version") or 0) == ANALYSIS_SCHEMA_VERSION
            and len(analyzed) == expected_count
            and all(int(item.get("analysis_schema_version") or 0) == ANALYSIS_SCHEMA_VERSION for item in analyzed)
            and int(digest.get("analysis_schema_version") or 0) == ANALYSIS_SCHEMA_VERSION
            and int(digest.get("report_renderer_version") or 0) == REPORT_RENDERER_VERSION
            and str(digest.get("report_renderer_sha256") or "") == renderer_sha256
            and len(digested) == expected_count
            and all(
                int(item.get("analysis_schema_version") or 0) == ANALYSIS_SCHEMA_VERSION
                and bool(str(item.get("why_read") or "").strip())
                for item in digested
            )
            and (not recorded_report_sha or self._sha256_file(report_path) == recorded_report_sha)
            and self._audit_word_report(report_path)["ok"]
        )

    @staticmethod
    def _audit_word_report(path: Path) -> Dict[str, Any]:
        """Validate the report contract directly from OOXML before reuse or delivery."""
        errors: list[str] = []
        w = f"{{{WORD_NS}}}"
        try:
            with zipfile.ZipFile(path) as archive:
                document = ElementTree.fromstring(archive.read("word/document.xml"))
                styles = ElementTree.fromstring(archive.read("word/styles.xml"))
        except (OSError, KeyError, zipfile.BadZipFile, ElementTree.ParseError) as exc:
            return {"ok": False, "errors": [f"DOCX 结构无效：{type(exc).__name__}"]}

        style_map = {
            style.get(f"{w}styleId"): style
            for style in styles.findall(f"{w}style")
            if style.get(f"{w}styleId")
        }

        def check_style(style_id: str, *, east_asia: str, size: str, bold: bool = False) -> None:
            style = style_map.get(style_id)
            props = style.find(f"{w}rPr") if style is not None else None
            fonts = props.find(f"{w}rFonts") if props is not None else None
            if style is None or props is None or fonts is None:
                errors.append(f"缺少 {style_id} 字体样式")
                return
            if fonts.get(f"{w}eastAsia") != east_asia:
                errors.append(f"{style_id} 中文字体不是 {east_asia}")
            if fonts.get(f"{w}ascii") != "Times New Roman" or fonts.get(f"{w}hAnsi") != "Times New Roman":
                errors.append(f"{style_id} 英文/数字字体不是 Times New Roman")
            size_node = props.find(f"{w}sz")
            if size_node is None or size_node.get(f"{w}val") != size:
                errors.append(f"{style_id} 字号不符合规范")
            if bold and props.find(f"{w}b") is None:
                errors.append(f"{style_id} 未加粗")

        check_style("Normal", east_asia="宋体", size="24")
        for style_id in ("Heading1", "Heading2", "Heading3"):
            check_style(style_id, east_asia="黑体", size="28", bold=True)

        title_run = None
        for paragraph in document.iter(f"{w}p"):
            if "论文前沿日报" not in "".join(node.text or "" for node in paragraph.iter(f"{w}t")):
                continue
            title_run = next(iter(paragraph.findall(f"{w}r")), None)
            if title_run is not None:
                break
        title_props = title_run.find(f"{w}rPr") if title_run is not None else None
        title_fonts = title_props.find(f"{w}rFonts") if title_props is not None else None
        title_size = title_props.find(f"{w}sz") if title_props is not None else None
        if (
            title_fonts is None
            or title_fonts.get(f"{w}eastAsia") != "黑体"
            or title_fonts.get(f"{w}ascii") != "Times New Roman"
            or title_size is None
            or title_size.get(f"{w}val") != "52"
            or title_props.find(f"{w}b") is None
        ):
            errors.append("报告标题不是黑体一号 26 pt，并使用 Times New Roman 处理英文/数字")

        page_sizes = document.findall(f".//{w}pgSz")
        if not page_sizes or any(
            node.get(f"{w}w") != "11906" or node.get(f"{w}h") != "16838"
            for node in page_sizes
        ):
            errors.append("页面尺寸不是 A4")
        for width in document.findall(f".//{w}tblW"):
            if width.get(f"{w}type") == "dxa" and int(width.get(f"{w}w") or 0) > 9411:
                errors.append("表格宽度超过正文区域")
                break
        return {"ok": not errors, "errors": errors}

    @staticmethod
    def _cleanup_unreferenced_pdfs(task: Dict[str, Any]) -> int:
        artifacts = task.get("artifacts") if isinstance(task.get("artifacts"), dict) else {}
        keep = {Path(str(value or "")).expanduser().resolve() for value in artifacts.get("pdfs") or []}
        run_dir = Path(str(task.get("run_dir") or "")).expanduser().resolve()
        removed = 0
        for track in TRACK_LABELS:
            track_dir = run_dir / track
            if not track_dir.is_dir():
                continue
            for path in track_dir.glob("*.pdf"):
                if path.resolve() in keep:
                    continue
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def _load_schedules(self) -> Dict[str, Dict[str, Any]]:
        try:
            value = json.loads(self._schedule_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(value, dict):
            return {}
        return {str(key): dict(item) for key, item in value.items() if isinstance(item, dict)}

    def _load_tasks(self) -> Dict[str, Dict[str, Any]]:
        try:
            value = json.loads(self._tasks_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(value, dict):
            return {}
        return {str(key): dict(item) for key, item in value.items() if isinstance(item, dict)}

    def _recover_incomplete_tasks(self) -> None:
        recover = []
        with self._lock:
            for task_id, task in self._tasks.items():
                if task.get("status") not in {"queued", "running", "cancel_requested"}:
                    continue
                now = self._now()
                task.update({
                    "status": "queued", "stage": "recovered", "updated_at": now,
                    "stage_started_at": now, "error": "",
                })
                task.setdefault("trace", []).append({"stage": "recovered", "at": now, "message": "应用重启后已恢复任务，将从可幂等的检索阶段重跑"})
                self._cancel_events[task_id] = threading.Event()
                recover.append(task_id)
            if recover:
                self._persist_tasks_locked()
        for task_id in recover:
            self._submit_task(task_id, str(self._tasks[task_id].get("user_id") or "default_user"), "")

    def _cleanup_expired_tasks(self, now: Optional[datetime] = None) -> int:
        current = now or datetime.now(ZoneInfo("Asia/Shanghai"))
        cutoff = (current.date() - timedelta(days=self.retention_days)).isoformat()
        removed = 0
        with self._lock:
            for task in self._tasks.values():
                if task.get("status") not in {"completed", "failed", "cancelled", "interrupted", "superseded"}:
                    continue
                task_date = str(task.get("date") or "")
                if not DATE_RE.match(task_date) or task_date >= cutoff:
                    continue
                run_dir = Path(str(task.get("run_dir") or "")).expanduser().resolve()
                user_root = self._user_root(str(task.get("user_id") or "default_user")).resolve()
                if run_dir.is_relative_to(user_root) and run_dir.is_dir():
                    shutil.rmtree(run_dir, ignore_errors=True)
                now_text = self._now()
                task.update({
                    "success": False,
                    "status": "expired",
                    "stage": "expired",
                    "updated_at": now_text,
                    "artifacts": {},
                    "error": f"产物已按 {self.retention_days} 天保留策略清理",
                })
                task.setdefault("trace", []).append({
                    "stage": "expired", "at": now_text,
                    "message": f"任务产物已按 {self.retention_days} 天保留策略清理",
                })
                removed += 1
            if removed:
                self._persist_tasks_locked()
        return removed

    def purge_user(self, user_id: str) -> None:
        """Remove completed local task metadata and artifacts for one owner."""
        owner = str(user_id or "")
        if not owner:
            return
        with self._lock:
            active = [
                task_id
                for task_id, task in self._tasks.items()
                if self._owns(task, owner) and task.get("status") in {"queued", "running", "cancel_requested"}
            ]
            if active:
                raise RuntimeError("仍有论文任务正在运行，暂不能删除账号")
            for task_id in [task_id for task_id, task in self._tasks.items() if self._owns(task, owner)]:
                self._tasks.pop(task_id, None)
                self._cancel_events.pop(task_id, None)
            self._schedules.pop(owner, None)
            self._persist_tasks_locked()
            self._persist_schedules_locked()
        user_root = self._user_root(owner).resolve()
        if user_root.is_relative_to(self.output_root.resolve()):
            shutil.rmtree(user_root, ignore_errors=True)

    def _persist_tasks_locked(self) -> None:
        self._write_json(self._tasks_path, self._tasks)

    def _persist_schedules_locked(self) -> None:
        self._write_json(self._schedule_path, self._schedules)

    @staticmethod
    def _public_schedule(item: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ok": True,
            "success": True,
            "skill_id": SKILL_ID,
            **{key: value for key, value in dict(item).items() if key not in {"user_id", "mailto"}},
        }

    @staticmethod
    def _owner_hash(user_id: str) -> str:
        return hashlib.sha256(str(user_id or "default_user").encode("utf-8")).hexdigest()[:12]

    def _task(self, task_id: str) -> Dict[str, Any]:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                raise KeyError("论文日报任务不存在")
            return dict(task)

    def _owns(self, task: Dict[str, Any], user_id: str) -> bool:
        owner = str(user_id or "default_user")
        return str(task.get("user_id") or "") == owner or str(task.get("owner_hash") or "") == self._owner_hash(owner)

    def _update(self, task_id: str, message: str = "", **values: Any) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            now = self._now()
            previous_stage = str(task.get("stage") or "")
            next_stage = str(values.get("stage") or previous_stage)
            if previous_stage and next_stage != previous_stage:
                try:
                    previous_at = datetime.fromisoformat(
                        str(task.get("stage_started_at") or task.get("updated_at") or task.get("created_at") or now)
                    )
                    current_at = datetime.fromisoformat(now)
                    elapsed_ms = max(0, int((current_at - previous_at).total_seconds() * 1000))
                    timings = task.setdefault("stage_timings_ms", {})
                    timings[previous_stage] = int(timings.get(previous_stage) or 0) + elapsed_ms
                except (TypeError, ValueError):
                    pass
                values["stage_started_at"] = now
            task.update(values)
            task["updated_at"] = now
            if message:
                task["message"] = message
                task.setdefault("trace", []).append({"stage": task.get("stage"), "at": task["updated_at"], "message": message})
            snapshot = dict(task)
            self._persist_tasks_locked()
        run_dir = Path(str(snapshot.get("run_dir") or ""))
        if run_dir:
            try:
                run_dir.mkdir(parents=True, exist_ok=True)
                self._write_json(run_dir / "run.json", self._public(snapshot))
            except OSError:
                pass

    @staticmethod
    def _public(task: Dict[str, Any]) -> Dict[str, Any]:
        return {key: value for key, value in dict(task).items() if key not in {"user_id", "owner_hash", "mailto"}}

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._lock:
            for task_id, task in self._tasks.items():
                if task.get("status") in {"queued", "running", "cancel_requested"}:
                    self._cancel_events.setdefault(task_id, threading.Event()).set()
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self.run_queue is not None:
            self.run_queue.shutdown()

    @staticmethod
    def _bounded_full_text(text: str, max_chars: int = 70000) -> str:
        if len(text) <= max_chars:
            return text
        head = int(max_chars * 0.6)
        tail = max_chars - head
        return text[:head] + "\n\n[中间正文因模型上下文上限省略，但已完成全文文本提取]\n\n" + text[-tail:]

    @staticmethod
    def _parse_json_object(raw: str) -> Dict[str, Any]:
        text = str(raw or "").lstrip("\ufeff").strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            # Decode one complete object at a time instead of using a greedy
            # regex, which breaks when the model adds a second JSON object or
            # braces inside a quoted evidence sentence.
            decoder = json.JSONDecoder()
            value = None
            for index, char in enumerate(text):
                if char != "{":
                    continue
                try:
                    candidate, _ = decoder.raw_decode(text[index:])
                except json.JSONDecodeError:
                    continue
                if isinstance(candidate, dict):
                    value = candidate
                    break
            if value is None:
                raise AnalysisJSONError(
                    "模型未返回可解析的论文分析 JSON",
                    raw_chars=len(text),
                    raw_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                ) from exc
        if not isinstance(value, dict):
            raise RuntimeError("论文分析结果不是 JSON 对象")
        return value

    @staticmethod
    def _write_json(path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, path)

    @staticmethod
    def _text_or_missing(value: Any) -> str:
        text = str(value or "").strip()
        return text or "未报告"

    @classmethod
    def _list_or_missing(cls, value: Any) -> list[str]:
        items = [str(item).strip() for item in value] if isinstance(value, list) else []
        return [item for item in items if item] or ["未报告"]

    @staticmethod
    def _validate_date(value: str) -> str:
        selected = str(value or "").strip() or datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        if not DATE_RE.fullmatch(selected):
            raise ValueError("date 必须是 YYYY-MM-DD")
        try:
            date.fromisoformat(selected)
        except ValueError as exc:
            raise ValueError("date 不是有效日期") from exc
        return selected

    @staticmethod
    def _validate_mailto(value: str) -> str:
        contact = str(value or "").strip()
        if contact and not re.fullmatch(r"[^@\s]{1,64}@[^@\s]{1,190}", contact):
            raise ValueError("mailto 不是有效邮箱")
        return contact

    @staticmethod
    def _validate_clock(value: str) -> str:
        clock = str(value or "08:00").strip()
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", clock):
            raise ValueError("time_local 必须是 HH:MM（24 小时制）")
        return clock

    @staticmethod
    def _validate_timezone(value: str) -> str:
        zone = str(value or "Asia/Shanghai").strip()
        try:
            ZoneInfo(zone)
        except Exception as exc:
            raise ValueError("timezone 不是有效的 IANA 时区") from exc
        return zone

    @staticmethod
    def _command_error(result: subprocess.CompletedProcess[str]) -> str:
        return str(result.stderr or result.stdout or "").strip()[-800:]

    @staticmethod
    def _now() -> str:
        return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
