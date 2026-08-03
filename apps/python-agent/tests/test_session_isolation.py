from __future__ import annotations

import inspect
import threading
from pathlib import Path
from types import SimpleNamespace

from internal.agent.agent import UnifiedAgent
from internal.agent.intent_router import classify_intent
from internal.infra.infra import Infrastructure


class _FakeLLM:
    def embed(self, _text, purpose="document"):
        return [1.0]


class _FakeInfra:
    def __init__(self):
        self.summary_loads = []
        self.recent_history = {}

    def load_long_term_items(self, _user_id="default_user"):
        return []

    def load_preferences(self, _user_id):
        return {}

    def load_latest_conversation_summary(self, user_id, session_id="default"):
        self.summary_loads.append((user_id, session_id))
        return None

    def load_recent_chat_history(self, user_id, session_id="default", *, after_offset=0, limit=10):
        return list(self.recent_history.get((user_id, session_id), []))[-limit:]


def _bare_agent() -> UnifiedAgent:
    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent.cfg = SimpleNamespace(
        short_term_max_turns=5,
        memory_embedding_enabled=False,
        conversation_summary_enabled=True,
        conversation_summary_trigger_messages=8,
        conversation_summary_trigger_tokens=3200,
        conversation_summary_keep_recent_messages=4,
        conversation_summary_max_chars=900,
    )
    agent.inf = _FakeInfra()
    agent.llm = _FakeLLM()
    agent._request_local = threading.local()
    agent._profile_lock = threading.RLock()
    agent._profiles = {}
    return agent


def test_same_user_sessions_isolate_short_term_summary_and_pending_topic():
    agent = _bare_agent()

    agent._ensure_user_context("alice", "session-a")
    session_a_stm = agent.stm
    session_a_ltm = agent.ltm
    session_a_preference = agent.preference
    session_a = agent._current_session_state()
    session_a_stm.add("user", "Go 当前支持策略")
    session_a["pending_learning_topic"] = "Docker 和 K8s 怎么学"
    session_a["conversation_summary"].text = "只属于 session-a"

    agent._ensure_user_context("alice", "session-b")
    session_b = agent._current_session_state()

    assert agent.stm.get() == []
    assert session_b.get("pending_learning_topic") is None
    assert session_b["conversation_summary"].text == ""
    assert agent.ltm is session_a_ltm
    assert agent.preference is session_a_preference

    agent._ensure_user_context("alice", "session-a")
    assert agent.stm is session_a_stm
    assert agent.stm.get()[-1]["content"] == "Go 当前支持策略"
    assert agent._current_session_state()["pending_learning_topic"] == "Docker 和 K8s 怎么学"


def test_punctuated_continue_requires_clarification():
    result = classify_intent("继续。", rag_loaded=True)

    assert result.need_clarification is True
    assert result.intent == "clarify"


def test_chat_history_schema_and_queries_are_session_scoped():
    source = inspect.getsource(Infrastructure)

    assert "session_id TEXT NOT NULL DEFAULT 'default'" in source
    assert "ALTER TABLE chat_history ADD COLUMN IF NOT EXISTS session_id" in source
    assert "chat_history_user_session_created_idx" in source
    assert "INSERT INTO chat_history (user_id, session_id, role, content)" in source
    assert "WHERE user_id = %s AND session_id = %s" in source


def test_frontend_sends_current_session_for_chat_multimodal_and_resume():
    frontend = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    html = frontend.read_text(encoding="utf-8")

    assert "session_id: currentId || 'default'" in html
    assert "body.append('session_id', currentId || 'default')" in html


def test_session_restores_recent_messages_after_persisted_summary():
    agent = _bare_agent()
    agent.inf.recent_history[("alice", "session-a")] = [
        {"role": "user", "content": "重启前的最近问题"},
        {"role": "assistant", "content": "重启前的最近回答"},
    ]

    agent._ensure_user_context("alice", "session-a")

    assert agent.stm.get() == [
        {"role": "user", "content": "重启前的最近问题"},
        {"role": "assistant", "content": "重启前的最近回答"},
    ]
