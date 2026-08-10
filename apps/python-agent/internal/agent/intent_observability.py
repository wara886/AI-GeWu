from __future__ import annotations

import json
import subprocess
from typing import Any, Iterable, Mapping

from internal.agent.intent_contract import classify_contract_failure


FAILURE_CLASSES = frozenset({
    "contract_error",
    "internal_error",
    "parse_error",
    "protocol_error",
    "provider_error",
    "timeout",
    "transport_error",
})


def classify_failure(exc: BaseException) -> str:
    chain = list(_exception_chain(exc))
    names = {type(item).__name__.lower() for item in chain}
    messages = " ".join(str(item).lower() for item in chain)
    if any(isinstance(item, (TimeoutError, subprocess.TimeoutExpired)) for item in chain) or "timed out" in messages:
        return "timeout"
    if "contracterror" in names:
        return "contract_error"
    if any(isinstance(item, json.JSONDecodeError) for item in chain):
        return "parse_error"
    if any(isinstance(item, (ConnectionError, OSError)) for item in chain):
        return "transport_error"
    if any(marker in messages for marker in ("invalid event json", "no assistant message", "protocol")):
        return "protocol_error"
    if any(marker in names for marker in ("codexresponsesclierror", "httperror", "requestexception")):
        return "provider_error"
    if isinstance(exc, RuntimeError):
        return "provider_error"
    return "internal_error"


def classify_failure_reason(exc: BaseException) -> str:
    explicit = str(getattr(exc, "reason_code", "") or "")
    if explicit:
        return explicit
    failure_class = classify_failure(exc)
    chain = list(_exception_chain(exc))
    messages = " ".join(str(item).casefold() for item in chain)
    if failure_class == "contract_error":
        return classify_contract_failure(exc)
    if failure_class == "timeout":
        return "transport_timeout"
    if failure_class == "parse_error":
        return "protocol_json_decode"
    if failure_class == "protocol_error":
        if "no assistant message" in messages:
            return "protocol_missing_message"
        return "protocol_event_invalid"
    if failure_class == "provider_error":
        if any(marker in messages for marker in ("401", "403", "unauthorized", "forbidden", "invalid_api_key")):
            return "provider_auth_error"
        if any(marker in messages for marker in ("429", "rate limit", "too many requests")):
            return "provider_rate_limited"
        if any(marker in messages for marker in ("500", "502", "503", "504", "bad gateway", "unavailable")):
            return "provider_unavailable"
        if "schema" in messages:
            return "provider_schema_rejected"
        return "provider_error"
    if failure_class == "transport_error":
        return "transport_connection_error"
    return "internal_error"


def build_decision_trace(shadow: Mapping[str, Any]) -> dict[str, Any]:
    request_context = shadow.get("request_context")
    context = request_context if isinstance(request_context, Mapping) else {}
    planned_routes = _strings(shadow.get("planned_routes"))
    effective_routes = _strings(shadow.get("effective_planned_routes")) or planned_routes
    actual_routes = _strings(shadow.get("actual_routes"))
    raw_candidates = shadow.get("candidate_routes") or []
    candidates = [
        {
            "route": str(item.get("route") or ""),
            "domain": str(item.get("domain") or ""),
            "score": round(float(item.get("score") or 0.0), 4),
            "channel": str(item.get("channel") or ""),
        }
        for item in raw_candidates
        if isinstance(item, Mapping) and str(item.get("route") or "")
    ]
    comparison = str(shadow.get("route_comparison") or "unavailable")
    conflicts = _strings(shadow.get("context_conflicts"))
    planner_status = str(shadow.get("planner_status") or shadow.get("status") or "unavailable")
    needs_clarification = bool(
        shadow.get("effective_needs_clarification", shadow.get("needs_clarification", False))
    )
    decision_state = _decision_state(shadow, planner_status, needs_clarification)
    return {
        "schema_version": "intent-decision-trace-v1",
        "decision_state": decision_state,
        "diagnosis": _diagnosis(
            planner_status=planner_status,
            comparison=comparison,
            conflicts=conflicts,
            needs_clarification=needs_clarification,
        ),
        "deterministic_context": {
            "explicit": bool(context.get("explicit", False)),
            "intent_override": str(context.get("intent_override") or ""),
            "multimodal_context_count": max(0, int(context.get("multimodal_context_count") or 0)),
            "route_lock": str(context.get("route_lock") or ""),
            "selected_tool_count": max(0, int(context.get("selected_tool_count") or 0)),
            "use_rag": bool(context.get("use_rag", False)),
            "use_web": bool(context.get("use_web", False)),
        },
        "planner": {
            "status": planner_status,
            "planned_intent_count": max(0, int(shadow.get("planned_intent_count") or 0)),
            "planned_routes": planned_routes,
            "effective_routes": effective_routes,
            "needs_clarification": needs_clarification,
            "guard_count": len(shadow.get("guards") or []),
            "safety_action": str(shadow.get("safety_action") or ""),
        },
        "routing_scope": {
            "value": str(shadow.get("routing_scope") or "capability"),
            "reason": str(shadow.get("routing_scope_reason") or "not_classified"),
            "request_kind_candidates": _strings(shadow.get("request_kind_candidates")),
            "candidate_domains": _strings(shadow.get("candidate_domains")),
            "calibration_status": str(shadow.get("calibration_status") or "not_run"),
            "production_threshold_eligible": bool(
                shadow.get("production_threshold_eligible", False)
            ),
        },
        "candidate_retrieval": {
            "candidates": candidates,
            "global_fallback": bool(shadow.get("global_route_fallback", False)),
            "method": str(shadow.get("candidate_recall_method") or "not_run"),
        },
        "outcome": {
            "actual_mode": str(shadow.get("actual_mode") or ""),
            "actual_routes": actual_routes,
            "comparison": comparison,
            "coverage": round(float(shadow.get("planned_route_coverage") or 0.0), 4),
            "route_decision_source": str(shadow.get("route_decision_source") or ""),
            "context_conflicts": conflicts,
        },
    }


def _exception_chain(exc: BaseException) -> Iterable[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _strings(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return []
    return list(dict.fromkeys(str(item or "").strip() for item in value if str(item or "").strip()))


def _decision_state(shadow: Mapping[str, Any], planner_status: str, needs_clarification: bool) -> str:
    if planner_status not in {"ok", "completed"}:
        return "error"
    safety_action = str(shadow.get("safety_action") or "allow")
    if safety_action == "refuse":
        return "refuse"
    routing_scope = str(shadow.get("routing_scope") or "capability")
    if routing_scope in {"oos", "bypass"}:
        return routing_scope
    if needs_clarification or str(shadow.get("actual_mode") or "") == "clarify":
        return "clarify"
    if any(bool(item.get("requires_confirmation")) for item in shadow.get("intents") or [] if isinstance(item, Mapping)):
        return "confirm"
    return "resolved"


def _diagnosis(*, planner_status: str, comparison: str, conflicts: list[str], needs_clarification: bool) -> str:
    if planner_status not in {"ok", "completed"}:
        return "planner_unavailable"
    if conflicts:
        return "policy_context_conflict"
    if comparison == "match":
        return "aligned"
    if comparison in {"mismatch", "partial"} and needs_clarification:
        return "clarification_disagreement"
    if comparison in {"mismatch", "partial"}:
        return "route_disagreement"
    return "not_compared"


__all__ = [
    "FAILURE_CLASSES",
    "build_decision_trace",
    "classify_failure",
    "classify_failure_reason",
]
