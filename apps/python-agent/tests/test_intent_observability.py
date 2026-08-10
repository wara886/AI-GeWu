from __future__ import annotations

import json
import subprocess

import pytest

from internal.agent.intent_observability import (
    build_decision_trace,
    classify_failure,
    classify_failure_reason,
)


def test_decision_trace_is_query_free_and_explains_route_disagreement():
    trace = build_decision_trace({
        "planner_status": "ok",
        "request_context": {
            "explicit": True,
            "selected_tool_count": 0,
            "use_rag": False,
            "use_web": True,
        },
        "planned_intent_count": 2,
        "planned_routes": ["web", "chat"],
        "effective_planned_routes": ["web", "chat"],
        "actual_mode": "web",
        "actual_routes": ["web"],
        "route_comparison": "partial",
        "planned_route_coverage": 0.5,
        "query": "private query must not leak",
    })

    assert trace["diagnosis"] == "route_disagreement"
    assert trace["decision_state"] == "resolved"
    assert trace["outcome"]["actual_routes"] == ["web"]
    assert "private query" not in repr(trace)


def test_decision_trace_distinguishes_confirmation_and_policy_conflict():
    trace = build_decision_trace({
        "status": "completed",
        "intents": [{"requires_confirmation": True}],
        "planned_routes": ["tool"],
        "effective_planned_routes": ["chat"],
        "actual_routes": ["chat"],
        "route_comparison": "match",
        "context_conflicts": ["web_forbidden_by_query"],
    })

    assert trace["decision_state"] == "confirm"
    assert trace["diagnosis"] == "policy_context_conflict"


def test_decision_trace_exposes_uncalibrated_bypass_without_threshold_authority():
    trace = build_decision_trace({
        "status": "completed",
        "routing_scope": "bypass",
        "routing_scope_reason": "social_or_acknowledgement",
        "request_kind_candidates": [],
        "candidate_domains": [],
        "calibration_status": "uncalibrated",
        "production_threshold_eligible": False,
        "planned_routes": ["chat"],
        "actual_routes": ["chat"],
        "route_comparison": "match",
    })

    assert trace["decision_state"] == "bypass"
    assert trace["routing_scope"]["calibration_status"] == "uncalibrated"
    assert trace["routing_scope"]["production_threshold_eligible"] is False


def test_failure_classifier_uses_exception_chain_without_exposing_message():
    try:
        try:
            raise subprocess.TimeoutExpired("secret-command", 1)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("provider secret") from exc
    except RuntimeError as exc:
        assert classify_failure(exc) == "timeout"

    try:
        try:
            json.loads("not-json")
        except json.JSONDecodeError as exc:
            raise RuntimeError("bad protocol") from exc
    except RuntimeError as exc:
        assert classify_failure(exc) == "parse_error"


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (ConnectionError("private endpoint"), "transport_error"),
        (OSError("private socket"), "transport_error"),
        (RuntimeError("provider rejected request"), "provider_error"),
        (ValueError("invalid event JSON with private output"), "protocol_error"),
        (LookupError("unexpected internal branch"), "internal_error"),
    ],
)
def test_failure_classifier_covers_aggregate_fault_taxonomy(failure, expected):
    assert classify_failure(failure) == expected


def test_named_provider_adapter_error_maps_to_provider_class():
    adapter_error = type("CodexResponsesCLIError", (Exception,), {})
    assert classify_failure(adapter_error("private upstream response")) == "provider_error"


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (TimeoutError("private timeout"), "transport_timeout"),
        (RuntimeError("unexpected status 502 private upstream"), "provider_unavailable"),
        (RuntimeError("unexpected status 429 private upstream"), "provider_rate_limited"),
        (RuntimeError("invalid event JSON private output"), "protocol_event_invalid"),
        (ConnectionError("private endpoint"), "transport_connection_error"),
    ],
)
def test_failure_reason_classifier_is_specific_without_returning_message(failure, expected):
    assert classify_failure_reason(failure) == expected
    assert "private" not in classify_failure_reason(failure)
