"""User-isolated quality feedback, diagnosis and reviewed-case lifecycle."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from internal.security import redact_sensitive_text


FEEDBACK_REASONS = frozenset({
    "answer_incorrect", "attachment_unread", "attachment_parse_error",
    "missing_citation", "retrieval_irrelevant", "content_outdated",
    "tool_skill_failure", "format_issue", "other",
})
ROOT_CAUSES = frozenset({
    "attachment_parse", "data_quality", "retrieval_recall", "fusion_ranking",
    "model_generation", "tool_failure", "workflow", "artifact_delivery",
    "frontend", "context_routing", "unknown",
})
REVIEW_STATUSES = frozenset({"pending", "reviewed", "rejected"})


class FeedbackValidationError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_text(value: Any, limit: int = 500) -> str:
    return redact_sensitive_text(value or "").strip()[:limit]


def _safe_metadata(value: Any) -> Dict[str, Any]:
    """Keep identifiers/version flags, never arbitrary document or prompt bodies."""
    if not isinstance(value, dict):
        return {}
    allowed = {
        "parser_status", "retrieval_hit", "correct_in_candidates", "correct_in_top10",
        "evidence_in_context", "tool_status", "task_status", "artifact_status",
        "frontend_error", "candidate_rank", "http_status", "error_code",
        "rag_requested", "rag_executed", "web_requested", "web_executed",
        "attachment_context_count", "context_fusion_expected", "context_fusion_executed",
    }
    cleaned = {}
    for key, item in value.items():
        if str(key) not in allowed:
            continue
        cleaned[str(key)] = item if isinstance(item, (bool, int, float)) else _safe_text(item, 120)
    return cleaned


def diagnose(reason: str, signals: Dict[str, Any]) -> Dict[str, Any]:
    """Return an explainable *candidate* root cause; review remains mandatory."""
    rules = (
        ("attachment_parse", lambda: reason in {"attachment_unread", "attachment_parse_error"}
         or signals.get("parser_status") in {"empty", "failed", "insufficient_text"},
         "附件未读取、解析失败或有效文本不足"),
        ("tool_failure", lambda: reason == "tool_skill_failure"
         or signals.get("tool_status") in {"timeout", "429", "failed", "circuit_open"},
         "工具或 Skill Trace 显示失败、超时、限流或熔断"),
        ("artifact_delivery", lambda: signals.get("task_status") == "completed"
         and signals.get("artifact_status") in {"missing", "unreadable"},
         "任务已完成但产物缺失或不可读取"),
        ("frontend", lambda: reason == "format_issue" or bool(signals.get("frontend_error")),
         "客户端渲染、格式或交互出现异常"),
        ("context_routing", lambda: (
            signals.get("rag_requested") is True and signals.get("rag_executed") is False
         ) or (
            signals.get("context_fusion_expected") is True
            and signals.get("context_fusion_executed") is False
         ), "请求的知识库或附件上下文没有进入统一执行链"),
        ("retrieval_recall", lambda: reason in {"missing_citation", "retrieval_irrelevant"}
         and signals.get("retrieval_hit") in {False, "false", "0"},
         "候选召回阶段未发现目标证据"),
        ("fusion_ranking", lambda: bool(signals.get("correct_in_candidates"))
         and not bool(signals.get("correct_in_top10")),
         "正确证据已被召回，但融合或重排后未进入 Top10"),
        ("model_generation", lambda: reason == "answer_incorrect"
         and bool(signals.get("evidence_in_context")),
         "正确证据已进入模型上下文，但生成结果仍然错误"),
        ("data_quality", lambda: reason == "content_outdated", "数据源缺失、错误或内容过时"),
        ("workflow", lambda: signals.get("task_status") in {"stuck", "invalid_transition"},
         "任务状态机或工作流发生异常"),
    )
    for label, predicate, explanation in rules:
        if predicate():
            return {"candidate": label, "explanation": explanation, "rule_version": "quality-rules-v1"}
    return {"candidate": "unknown", "explanation": "现有信号不足，等待人工复核", "rule_version": "quality-rules-v1"}


class QualityFeedbackService:
    """PostgreSQL repository with a deterministic in-memory fallback for tests/dev."""

    def __init__(self, infrastructure):
        self.inf = infrastructure
        self._lock = threading.RLock()
        self._events: Dict[str, Dict[str, Any]] = {}
        self._deleted: Dict[str, str] = {}
        self._cases: Dict[str, Dict[str, Any]] = {}

    @property
    def _pg(self):
        return getattr(self.inf, "_pg", None)

    def create_feedback(self, owner_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        rating = str(payload.get("rating") or "")
        reason = str(payload.get("reason") or "")
        if rating not in {"up", "down"}:
            raise FeedbackValidationError("rating 必须为 up 或 down")
        if rating == "down" and reason not in FEEDBACK_REASONS:
            raise FeedbackValidationError("点踩必须选择有效原因")
        if rating == "up" and reason and reason not in FEEDBACK_REASONS:
            raise FeedbackValidationError("反馈原因无效")
        signals = _safe_metadata(payload.get("signals"))
        diagnosis = diagnose(reason, signals)
        event = {
            "feedback_id": "fb_" + uuid.uuid4().hex,
            "owner_id": owner_id,
            "rating": rating,
            "reason": reason,
            "comment": _safe_text(payload.get("comment"), 1000),
            "session_id": _safe_text(payload.get("session_id"), 128),
            "message_id": _safe_text(payload.get("message_id"), 128),
            "task_id": _safe_text(payload.get("task_id"), 128),
            "trace_id": _safe_text(payload.get("trace_id"), 128),
            "artifact_id": _safe_text(payload.get("artifact_id"), 128),
            "document_id": _safe_text(payload.get("document_id"), 128),
            "model": _safe_text(payload.get("model"), 128),
            "provider": _safe_text(payload.get("provider"), 128),
            "parser_version": _safe_text(payload.get("parser_version"), 128),
            "rag_version": _safe_text(payload.get("rag_version"), 128),
            "skill_version": _safe_text(payload.get("skill_version"), 128),
            "diagnosis": diagnosis,
            "signals": signals,
            "created_at": _now(),
        }
        if self._pg:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO quality_feedback_events
                    (feedback_id, owner_id, payload) VALUES (%s, %s, %s::jsonb)""",
                    (event["feedback_id"], owner_id, json.dumps(event, ensure_ascii=False)),
                )
        else:
            with self._lock:
                self._events[event["feedback_id"]] = deepcopy(event)
        return self._public(event)

    def list_feedback(self, owner_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        if self._pg:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT e.payload FROM quality_feedback_events e
                    LEFT JOIN quality_feedback_tombstones t ON t.feedback_id=e.feedback_id
                    WHERE e.owner_id=%s AND t.feedback_id IS NULL
                    ORDER BY e.created_at DESC LIMIT %s""", (owner_id, max(1, min(limit, 500))),
                )
                return [self._public(row[0]) for row in cur.fetchall()]
        with self._lock:
            rows = [v for k, v in self._events.items() if v["owner_id"] == owner_id and k not in self._deleted]
        return [self._public(v) for v in sorted(rows, key=lambda x: x["created_at"], reverse=True)[:limit]]

    def delete_feedback(self, owner_id: str, feedback_id: str) -> bool:
        """Append a tombstone; the original audit event remains immutable."""
        if self._pg:
            with self._pg.cursor() as cur:
                cur.execute("SELECT 1 FROM quality_feedback_events WHERE feedback_id=%s AND owner_id=%s", (feedback_id, owner_id))
                if not cur.fetchone():
                    return False
                cur.execute(
                    "INSERT INTO quality_feedback_tombstones(feedback_id, owner_id) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                    (feedback_id, owner_id),
                )
            return True
        with self._lock:
            event = self._events.get(feedback_id)
            if not event or event["owner_id"] != owner_id:
                return False
            self._deleted[feedback_id] = _now()
            return True

    def create_case(self, owner_id: str, feedback_id: str) -> Dict[str, Any]:
        event = self._find(owner_id, feedback_id)
        if not event:
            raise KeyError(feedback_id)
        fingerprint = hashlib.sha256("|".join([
            owner_id, event.get("message_id", ""), event.get("reason", ""),
            event.get("diagnosis", {}).get("candidate", "unknown"),
        ]).encode()).hexdigest()
        existing = self._case_by_fingerprint(owner_id, fingerprint)
        if existing:
            return existing
        case = {
            "case_id": "qc_" + uuid.uuid4().hex,
            "owner_id": owner_id,
            "feedback_id": feedback_id,
            "fingerprint": fingerprint,
            "review_status": "pending",
            "candidate_root_cause": event["diagnosis"]["candidate"],
            "reviewed_root_cause": "",
            "review_note": "",
            "baseline_version": "",
            "candidate_version": "",
            "regression_status": "pending",
            "created_at": _now(),
            "reviewed_at": "",
        }
        if self._pg:
            with self._pg.cursor() as cur:
                cur.execute("INSERT INTO quality_cases(case_id, owner_id, fingerprint, payload) VALUES (%s,%s,%s,%s::jsonb)",
                            (case["case_id"], owner_id, fingerprint, json.dumps(case, ensure_ascii=False)))
        else:
            with self._lock:
                self._cases[case["case_id"]] = deepcopy(case)
        return self._public(case)

    def review_case(self, owner_id: str, case_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        status = str(patch.get("review_status") or "")
        cause = str(patch.get("root_cause") or "")
        if status not in {"reviewed", "rejected"}:
            raise FeedbackValidationError("review_status 必须为 reviewed 或 rejected")
        if status == "reviewed" and cause not in ROOT_CAUSES:
            raise FeedbackValidationError("人工审核必须选择有效 root_cause")
        case = self._get_case(owner_id, case_id)
        if not case:
            raise KeyError(case_id)
        case.update({
            "review_status": status,
            "reviewed_root_cause": cause if status == "reviewed" else "",
            "review_note": _safe_text(patch.get("review_note"), 1000),
            "baseline_version": _safe_text(patch.get("baseline_version"), 128),
            "candidate_version": _safe_text(patch.get("candidate_version"), 128),
            "regression_status": _safe_text(patch.get("regression_status") or "pending", 64),
            "reviewed_at": _now(),
        })
        self._save_case(case)
        return self._public(case)

    def export_reviewed(self, owner_id: str) -> Dict[str, Any]:
        cases = [c for c in self._list_cases(owner_id) if c.get("review_status") == "reviewed"]
        fixtures = []
        for case in cases:
            event = self._find(owner_id, case["feedback_id"])
            if not event:
                continue
            fixtures.append({
                "case_id": case["case_id"], "message_id": event.get("message_id", ""),
                "reason": event.get("reason", ""), "root_cause": case.get("reviewed_root_cause", ""),
                "baseline_version": case.get("baseline_version", ""),
                "candidate_version": case.get("candidate_version", ""),
                "regression_status": case.get("regression_status", "pending"),
            })
        return {"schema_version": "quality-fixture-v1", "reviewed_only": True, "cases": fixtures}

    def list_cases(self, owner_id: str) -> List[Dict[str, Any]]:
        return [self._public(case) for case in self._list_cases(owner_id)]

    def _public(self, row: Dict[str, Any]) -> Dict[str, Any]:
        return {k: deepcopy(v) for k, v in row.items() if k != "owner_id"}

    def _find(self, owner_id: str, feedback_id: str) -> Optional[Dict[str, Any]]:
        if self._pg:
            with self._pg.cursor() as cur:
                cur.execute("SELECT payload FROM quality_feedback_events WHERE feedback_id=%s AND owner_id=%s", (feedback_id, owner_id))
                row = cur.fetchone()
                return row[0] if row else None
        row = self._events.get(feedback_id)
        return deepcopy(row) if row and row["owner_id"] == owner_id else None

    def _list_cases(self, owner_id: str) -> List[Dict[str, Any]]:
        if self._pg:
            with self._pg.cursor() as cur:
                cur.execute("SELECT payload FROM quality_cases WHERE owner_id=%s ORDER BY created_at", (owner_id,))
                return [row[0] for row in cur.fetchall()]
        return [deepcopy(v) for v in self._cases.values() if v["owner_id"] == owner_id]

    def _case_by_fingerprint(self, owner_id: str, fingerprint: str) -> Optional[Dict[str, Any]]:
        return next((self._public(c) for c in self._list_cases(owner_id) if c["fingerprint"] == fingerprint), None)

    def _get_case(self, owner_id: str, case_id: str) -> Optional[Dict[str, Any]]:
        return next((c for c in self._list_cases(owner_id) if c["case_id"] == case_id), None)

    def _save_case(self, case: Dict[str, Any]) -> None:
        if self._pg:
            with self._pg.cursor() as cur:
                cur.execute("UPDATE quality_cases SET payload=%s::jsonb, updated_at=NOW() WHERE case_id=%s AND owner_id=%s",
                            (json.dumps(case, ensure_ascii=False), case["case_id"], case["owner_id"]))
        else:
            with self._lock:
                self._cases[case["case_id"]] = deepcopy(case)
