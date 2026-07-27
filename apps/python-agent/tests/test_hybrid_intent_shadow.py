from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from internal.agent.agent import Response, UnifiedAgent
from internal.agent.hybrid_intent_shadow import (
    compile_hybrid_shadow,
    ContractError,
    HybridIntentShadowService,
    PROMPT_SHA256,
    should_schedule_hybrid_shadow,
)


QUERY = "联网查杭州天气，然后总结，不要下载"


def _model_response() -> str:
    return json.dumps({
        "plans": [{
            "plan_key": "p1",
            "intents": [
                {
                    "id": "i1",
                    "source_quotes": ["联网查杭州天气"],
                    "route": "web",
                    "dependencies": [],
                    "constraints": [],
                    "requires_confirmation": False,
                },
                {
                    "id": "i2",
                    "source_quotes": ["总结"],
                    "route": "chat",
                    "dependencies": ["i1"],
                    "constraints": [],
                    "requires_confirmation": False,
                },
            ],
            "global_constraints": [],
            "guards": [],
            "needs_clarification": False,
        }],
    }, ensure_ascii=False)


class FakeClient:
    def __init__(self, response: str = "", failure: Exception | None = None):
        self.response = response
        self.failure = failure

    def begin_usage(self):
        return None

    def chat_json(self, *_args, **_kwargs):
        if self.failure:
            raise self.failure
        return self.response

    def current_usage(self):
        return {"input_tokens": 120, "output_tokens": 80, "calls": 1}


def _shadow(**overrides):
    value = {
        "schema_version": "intent-shadow-v2",
        "planner_status": "ok",
        "query_sha256": "unused",
        "query_chars": len(QUERY),
        "request_context": {},
        "planned_intent_count": 2,
        "effective_needs_clarification": False,
        "actual_mode": "web",
        "actual_routes": ["web"],
    }
    value.update(overrides)
    return value


def _service_config(**overrides):
    value = {
        "hybrid_intent_shadow_enabled": True,
        "hybrid_intent_shadow_max_completion_tokens": 2048,
        "hybrid_intent_shadow_max_pending": 2,
        "hybrid_intent_shadow_timeout_s": 5,
        "llm_model": "test-model",
    }
    value.update(overrides)
    return SimpleNamespace(**value)


def test_product_prompt_matches_the_frozen_hybrid_v2_prompt():
    assert PROMPT_SHA256 == "458614630aae97136a4133ccde7e6aecda0a13174717e5b1ed6bdf4837b6522a"


def test_hybrid_shadow_runs_only_for_compound_or_unresolved_requests():
    assert should_schedule_hybrid_shadow(_shadow()) is True
    assert should_schedule_hybrid_shadow(_shadow(planned_intent_count=1, effective_needs_clarification=True)) is True
    assert should_schedule_hybrid_shadow(_shadow(planned_intent_count=1)) is False
    assert should_schedule_hybrid_shadow(_shadow(planner_status="error")) is False


def test_compile_hybrid_shadow_preserves_controls_and_does_not_store_query_text():
    result = compile_hybrid_shadow(
        QUERY,
        _shadow(),
        FakeClient(_model_response()),
        model="test-model",
    )
    assert result["status"] == "completed"
    assert result["parse_method"] == "structured_llm_hybrid_v2"
    assert result["planned_intent_count"] == 2
    assert result["intents"][1]["dependencies"] == ["i1"]
    assert result["global_constraints"] == ["no_download"]
    assert result["route_comparison"] == "partial"
    assert result["usage"]["calls"] == 1
    assert QUERY not in repr(result)
    assert "source_quotes" not in repr(result)
    assert "text" not in result["intents"][0]


def test_explicit_product_context_remains_authoritative_over_model_routes():
    result = compile_hybrid_shadow(
        QUERY,
        _shadow(
            route_decision_source="selected_tools",
            effective_planned_routes=["tool"],
            actual_mode="tool",
            actual_routes=["tool"],
        ),
        FakeClient(_model_response()),
        model="test-model",
    )
    assert result["route_decision_source"] == "selected_tools"
    assert result["effective_planned_routes"] == ["tool"]
    assert result["route_comparison"] == "match"


def test_contract_rejects_source_quotes_that_are_not_in_the_query():
    invalid = json.loads(_model_response())
    invalid["plans"][0]["intents"][0]["source_quotes"] = ["不存在的原文"]
    with pytest.raises(ContractError):
        compile_hybrid_shadow(
            QUERY,
            _shadow(),
            FakeClient(json.dumps(invalid, ensure_ascii=False)),
            model="test-model",
        )


def test_async_service_submit_returns_before_the_model_finishes():
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    observed = []

    class BlockingClient(FakeClient):
        def chat_json(self, *_args, **_kwargs):
            entered.set()
            assert release.wait(2)
            return _model_response()

    service = HybridIntentShadowService(_service_config(), client=BlockingClient())
    try:
        assert service.submit(QUERY, _shadow(), lambda result: (observed.append(result), completed.set())) is True
        assert entered.wait(1)
        assert not completed.is_set()
        release.set()
        assert completed.wait(2)
        assert observed[0]["status"] == "completed"
    finally:
        release.set()
        service.shutdown()


def test_provider_failure_is_sanitized_before_callback():
    completed = threading.Event()
    observed = []
    service = HybridIntentShadowService(
        _service_config(),
        client=FakeClient(failure=RuntimeError("provider failed for " + QUERY)),
    )
    try:
        assert service.submit(QUERY, _shadow(), lambda result: (observed.append(result), completed.set())) is True
        assert completed.wait(2)
        assert observed[0]["status"] == "provider_error"
        assert observed[0]["error_type"] == "RuntimeError"
        assert QUERY not in repr(observed[0])
    finally:
        service.shutdown()


def test_shutdown_marks_inflight_shadow_interrupted_exactly_once():
    entered = threading.Event()
    release = threading.Event()
    worker_finished = threading.Event()
    callback_finished = threading.Event()
    observed = []

    class BlockingClient(FakeClient):
        def chat_json(self, *_args, **_kwargs):
            entered.set()
            assert release.wait(2)
            worker_finished.set()
            return _model_response()

    service = HybridIntentShadowService(_service_config(), client=BlockingClient())
    assert service.submit(
        QUERY,
        _shadow(),
        lambda result: (observed.append(result), callback_finished.set()),
    ) is True
    assert entered.wait(1)

    assert service.shutdown() == 1
    assert callback_finished.wait(1)
    assert len(observed) == 1
    assert observed[0]["schema_version"] == "hybrid-intent-shadow-v1"
    assert observed[0]["status"] == "service_interrupted"
    assert observed[0]["query_chars"] == len(QUERY)
    assert observed[0]["model"] == "test-model"
    assert observed[0]["prompt_sha256"] == PROMPT_SHA256
    assert QUERY not in repr(observed[0])

    release.set()
    assert worker_finished.wait(1)
    assert service.shutdown() == 0
    assert len(observed) == 1


def test_terminal_snapshot_is_saved_before_async_shadow_patch():
    saved = {}

    class SnapshotRepository:
        def save(self, task_id, state_json):
            saved[task_id] = json.loads(state_json)

        def update_intent_shadow(self, task_id, owner_id, query_sha256, hybrid_shadow):
            state = saved.get(task_id)
            if not state or state.get("user_id") != owner_id:
                return False
            if (state.get("intent_shadow") or {}).get("query_sha256") != query_sha256:
                return False
            state["intent_shadow"]["hybrid_shadow"] = dict(hybrid_shadow)
            return True

    class ImmediateService:
        enabled = True

        def submit(self, _query, deterministic_shadow, callback):
            assert saved["task-hybrid"]["intent_shadow"]["hybrid_shadow"]["status"] == "scheduled"
            callback({
                "schema_version": "hybrid-intent-shadow-v1",
                "status": "completed",
                "query_sha256": deterministic_shadow["query_sha256"],
                "model": "test-model",
                "prompt_sha256": PROMPT_SHA256,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "estimated_cost": 0.01,
                    "calls": 1,
                },
            })
            return True

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent.user_id = "owner-1"
    agent.cfg = SimpleNamespace(
        intent_shadow_enabled=True,
        intent_shadow_user_ids=["owner-1"],
        hybrid_intent_shadow_enabled=True,
        llm_model="test-model",
    )
    usage_events = []
    agent.inf = SimpleNamespace(
        save_snapshot=lambda *_args: None,
        record_usage_event=lambda *args, **kwargs: usage_events.append((args, kwargs)),
    )
    agent.run_repository = SimpleNamespace(shadow_write=lambda *_args: None)
    agent.snapshot_repository = SnapshotRepository()
    agent.hybrid_intent_shadow_service = ImmediateService()
    runtime = SimpleNamespace(
        task_id="task-hybrid",
        snapshot=lambda: {"task_id": "task-hybrid", "status": "completed"},
    )
    response = Response(
        query=QUERY,
        answer="ok",
        mode="web",
        intent_shadow={
            "schema_version": "intent-shadow-v2",
            "planner_status": "ok",
            "query_sha256": "query-hash",
            "query_chars": len(QUERY),
            "request_context": {},
            "planned_intent_count": 2,
            "planned_routes": ["web", "chat"],
            "effective_planned_routes": ["web", "chat"],
            "needs_clarification": False,
        },
    )
    agent._save_runtime_snapshot(runtime, response)
    assert saved["task-hybrid"]["intent_shadow"]["hybrid_shadow"]["status"] == "completed"
    assert usage_events[0][0][:2] == ("owner-1", "hybrid_intent_shadow")
    assert usage_events[0][1]["input_tokens"] == 10
