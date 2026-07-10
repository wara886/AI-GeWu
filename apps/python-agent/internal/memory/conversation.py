# Conversation compression for per-session chat context.
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ConversationSummary:
    text: str = ""
    covered_messages: int = 0
    version: int = 0


@dataclass
class CompressionResult:
    messages: List[Dict[str, str]]
    summary: ConversationSummary = field(default_factory=ConversationSummary)
    compressed: bool = False


class ConversationCompressor:
    """Low-authority session summary; it is not long-term memory."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        trigger_messages: int = 12,
        keep_recent_messages: int = 6,
        max_summary_chars: int = 900,
    ):
        self.enabled = enabled
        self.trigger_messages = max(4, int(trigger_messages or 12))
        self.keep_recent_messages = max(2, int(keep_recent_messages or 6))
        self.max_summary_chars = max(160, int(max_summary_chars or 900))

    def compress(self, messages: List[Dict[str, str]]) -> CompressionResult:
        clean = [_clean_message(msg) for msg in messages if _clean_message(msg).get("content")]
        if not self.enabled or len(clean) <= self.trigger_messages:
            return CompressionResult(messages=clean)

        keep = min(self.keep_recent_messages, len(clean))
        older = clean[:-keep]
        recent = clean[-keep:]
        summary_text = self._summarize(older)
        summary = ConversationSummary(
            text=summary_text,
            covered_messages=len(older),
            version=1,
        )
        summary_msg = {
            "role": "system",
            "content": (
                "【会话摘要（低优先级，仅用于延续上下文；若与当前用户消息或最近对话冲突，以当前消息和最近对话为准）】\n"
                + summary_text
            ),
        }
        return CompressionResult(messages=[summary_msg] + recent, summary=summary, compressed=True)

    def _summarize(self, messages: List[Dict[str, str]]) -> str:
        user_goals: List[str] = []
        preferences: List[str] = []
        decisions: List[str] = []
        issues: List[str] = []
        recent_user: List[str] = []

        for msg in messages:
            role = msg.get("role", "")
            content = _strip_sensitive(msg.get("content", ""))
            if not content:
                continue
            compact = _compact(content)
            if role == "user":
                recent_user.append(compact)
                if _has_any(compact, ("目标", "想要", "希望", "要求", "优先", "先做", "继续", "修复", "对齐")):
                    user_goals.append(compact)
                if _has_any(compact, ("偏好", "喜欢", "不喜欢", "以后", "回答", "简洁", "冗杂")):
                    preferences.append(compact)
            else:
                if _has_any(compact, ("已完成", "修复", "验证", "通过", "提交", "推送", "对齐")):
                    decisions.append(compact)
                if _has_any(compact.lower(), ("失败", "报错", "打不开", "bug", "error", "failed", "timeout")):
                    issues.append(compact)

        lines: List[str] = []
        if user_goals:
            lines.append("用户目标/要求: " + "；".join(_dedupe_tail(user_goals, 5)))
        if preferences:
            lines.append("用户偏好: " + "；".join(_dedupe_tail(preferences, 4)))
        if decisions:
            lines.append("已确认进展: " + "；".join(_dedupe_tail(decisions, 4)))
        if issues:
            lines.append("遗留问题/风险: " + "；".join(_dedupe_tail(issues, 4)))
        if recent_user and not lines:
            lines.append("早期用户问题: " + "；".join(_dedupe_tail(recent_user, 5)))
        text = "\n".join(lines).strip() or "早期对话较长，已压缩；当前回答应优先依据用户最新问题和最近对话。"
        return _truncate(text, self.max_summary_chars)


def _clean_message(msg: Dict[str, str]) -> Dict[str, str]:
    return {
        "role": str((msg or {}).get("role") or "user"),
        "content": str((msg or {}).get("content") or "").strip(),
    }


def _compact(text: str, limit: int = 180) -> str:
    return _truncate(re.sub(r"\s+", " ", text).strip(), limit)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _has_any(text: str, markers) -> bool:
    return any(marker in text for marker in markers)


def _dedupe_tail(items: List[str], limit: int) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in reversed(items):
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
        if len(result) >= limit:
            break
    return list(reversed(result))


def _strip_sensitive(text: str) -> str:
    cleaned = text
    cleaned = re.sub(
        r"(?i)(api[_-]?key|token|secret|password|passwd|密码)\s*[:=]\s*['\"]?[^'\"\s,;]+",
        lambda match: f"{match.group(1)}=[已隐藏]",
        cleaned,
    )
    cleaned = re.sub(r"(?i)bearer\s+[a-z0-9._\-]+", "bearer [已隐藏]", cleaned)
    cleaned = re.sub(r"sk-[A-Za-z0-9_\-]{12,}", "sk-[已隐藏]", cleaned)
    return cleaned
