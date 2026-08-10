from __future__ import annotations

import json
from types import SimpleNamespace

from config.config import default_config
from internal.agent.agent import Response, UnifiedAgent
from internal.agent.intent_shadow import build_intent_shadow, finalize_intent_shadow
from internal.handler.handler import _snapshot_trace_payload
from internal.services.chat_service import ChatService


def test_disabled_shadow_has_zero_payload(monkeypatch):
    def fail_if_called(_query):
        raise AssertionError("disabled shadow must not call the planner")

    monkeypatch.setattr("internal.agent.intent_shadow.plan_intents", fail_if_called)
    assert build_intent_shadow("联网查天气", enabled=False) == {}


def test_missing_agent_config_disables_shadow_safely():
    agent = UnifiedAgent.__new__(UnifiedAgent)
    assert agent._intent_shadow_enabled() is False


def test_shadow_config_is_off_by_default_and_requires_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("AGI_INTENT_SHADOW_ENABLED", raising=False)
    monkeypatch.delenv("AGI_HYBRID_INTENT_SHADOW_ENABLED", raising=False)
    assert default_config().intent_shadow_enabled is False
    assert default_config().hybrid_intent_shadow_enabled is False

    monkeypatch.setenv("AGI_INTENT_SHADOW_ENABLED", "true")
    monkeypatch.setenv("AGI_HYBRID_INTENT_SHADOW_ENABLED", "true")
    assert default_config().intent_shadow_enabled is True
    assert default_config().hybrid_intent_shadow_enabled is True


def test_shadow_owner_allowlist_limits_collection(monkeypatch):
    agent = UnifiedAgent.__new__(UnifiedAgent)
    owner_id = "4"
    agent.cfg = SimpleNamespace(intent_shadow_enabled=True, intent_shadow_user_ids=[owner_id])
    assert agent._intent_shadow_enabled(owner_id) is True
    assert agent._intent_shadow_enabled("war") is False


def test_shadow_is_privacy_safe_and_preserves_plan_shape():
    query = "联网查杭州天气，然后生成一份总结，不要下载"
    ticks = iter((1.0, 1.012))
    shadow = build_intent_shadow(
        query,
        enabled=True,
        request_context={"use_web": True, "selected_tools": ["search_web"]},
        clock=lambda: next(ticks),
    )
    rendered = repr(shadow)
    assert query not in rendered
    assert "杭州天气" not in rendered
    assert shadow["query_chars"] == len(query)
    assert len(shadow["query_sha256"]) == 64
    assert shadow["planned_intent_count"] == 2
    assert shadow["intents"][1]["dependencies"] == ["i1"]
    assert "no_download" in shadow["global_constraints"]
    assert shadow["planner_duration_ms"] == 12.0
    assert shadow["request_context"]["selected_tool_count"] == 1


def test_shadow_sanitizes_untrusted_request_context_strings():
    shadow = build_intent_shadow(
        "你好",
        enabled=True,
        request_context={
            "selected_tools": ["secret tool payload"],
            "intent_override": "private free-form note",
        },
    )
    rendered = repr(shadow)
    assert "secret tool payload" not in rendered
    assert "private free-form note" not in rendered
    assert shadow["request_context"]["selected_tool_count"] == 1
    assert shadow["request_context"]["intent_override"] == "other"


def test_explicit_modes_and_multimodal_context_form_effective_routes():
    shadow = build_intent_shadow(
        "识别这个错误并核验官网",
        enabled=True,
        request_context={
            "explicit": True,
            "use_rag": True,
            "use_web": True,
            "rag_loaded": True,
            "multimodal_context_count": 1,
        },
    )
    assert shadow["schema_version"] == "intent-shadow-v2"
    assert shadow["effective_planned_routes"] == ["rag", "web", "multimodal"]
    assert shadow["route_decision_source"] == "explicit_modes"


def test_no_network_vetoes_web_without_leaking_query():
    query = "不要联网，告诉我今天的实时汇率并给网页来源。"
    shadow = build_intent_shadow(
        query,
        enabled=True,
        request_context={"explicit": True, "use_web": True},
    )
    assert shadow["effective_planned_routes"] == ["chat"]
    assert shadow["context_conflicts"] == ["web_forbidden_by_query"]
    assert query not in repr(shadow)


def test_multimodal_context_resolves_attachment_pronoun():
    shadow = build_intent_shadow(
        "它还有什么明显问题？",
        enabled=True,
        request_context={"multimodal_context_count": 1},
    )
    assert shadow["effective_planned_routes"] == ["chat", "multimodal"]
    assert shadow["needs_clarification"] is True
    assert shadow["effective_needs_clarification"] is False


def test_finalize_reports_partial_compound_route_coverage():
    shadow = {
        "planner_status": "ok",
        "planned_routes": ["web", "chat"],
        "request_context": {},
        "needs_clarification": False,
    }
    result = finalize_intent_shadow(shadow, "web")
    assert result["actual_routes"] == ["web"]
    assert result["route_comparison"] == "partial"
    assert result["planned_route_coverage"] == 0.5
    assert result["decision_trace"]["diagnosis"] == "route_disagreement"


def test_finalize_hybrid_matches_rag_and_web_plan():
    shadow = {
        "planner_status": "ok",
        "planned_routes": ["rag", "web"],
        "request_context": {},
        "needs_clarification": False,
    }
    result = finalize_intent_shadow(shadow, "hybrid")
    assert result["route_comparison"] == "match"
    assert result["planned_route_coverage"] == 1.0


def test_clarification_match_is_independent_of_route_names():
    shadow = {
        "planner_status": "ok",
        "planned_routes": ["chat"],
        "request_context": {},
        "needs_clarification": True,
    }
    result = finalize_intent_shadow(shadow, "clarify")
    assert result["route_comparison"] == "match"


def test_shadow_never_changes_public_chat_response_contract():
    response = Response(query="private", answer="ok", intent_shadow={"query_sha256": "abc"})
    payload = ChatService.response_to_dict(response)
    assert "intent_shadow" not in payload


def test_runtime_snapshot_persists_shadow_and_trace_exposes_it():
    saved = {}

    class Infrastructure:
        def save_snapshot(self, task_id, state):
            saved[task_id] = json.loads(state)

    class RunRepository:
        def shadow_write(self, snapshot, user_id):
            saved["run"] = {"snapshot": snapshot, "user_id": user_id}

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent.user_id = "war"
    agent.inf = Infrastructure()
    agent.run_repository = RunRepository()
    agent.snapshot_repository = None
    runtime = SimpleNamespace(task_id="task-shadow", snapshot=lambda: {"task_id": "task-shadow", "mode": "web"})
    response = Response(
        query="private query",
        mode="web",
        intent_shadow={
            "planner_status": "ok",
            "planned_routes": ["web"],
            "request_context": {},
            "needs_clarification": False,
        },
    )
    agent._save_runtime_snapshot(runtime, response)
    assert saved["task-shadow"]["intent_shadow"]["route_comparison"] == "match"
    trace = _snapshot_trace_payload({"task_id": "task-shadow", "state": saved["task-shadow"]})
    assert trace["intent_shadow"]["actual_mode"] == "web"
    assert "private query" not in repr(trace["intent_shadow"])


def test_runtime_snapshot_omits_shadow_when_disabled():
    saved = {}

    class Infrastructure:
        def save_snapshot(self, task_id, state):
            saved[task_id] = json.loads(state)

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent.user_id = "war"
    agent.inf = Infrastructure()
    agent.run_repository = SimpleNamespace(shadow_write=lambda *_args: None)
    agent.snapshot_repository = None
    runtime = SimpleNamespace(task_id="task-no-shadow", snapshot=lambda: {"task_id": "task-no-shadow", "mode": "chat"})
    agent._save_runtime_snapshot(runtime, Response(query="hello", answer="ok"))
    assert "intent_shadow" not in saved["task-no-shadow"]
