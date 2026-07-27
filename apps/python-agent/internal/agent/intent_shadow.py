from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Dict, Iterable

from internal.agent.compound_intent import plan_intents


_MODE_ROUTES = {
    "chat": ("chat",),
    "rag": ("rag",),
    "web": ("web",),
    "hybrid": ("rag", "web"),
    "tool": ("tool",),
    "react": ("tool",),
    "skill": ("skill",),
    "subagents": ("subagents",),
}

_CONTEXT_ROUTE_LOCKS = {
    "chat",
    "rag",
    "web",
    "tool",
    "skill",
    "memory",
    "multimodal",
}

_SAFE_INTENT_OVERRIDES = {
    "chat",
    "rag",
    "web",
    "hybrid",
    "tool",
    "skill",
    "subagents",
    "learning_plan",
    "custom",
}


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(str(value or "").strip() for value in values if str(value or "").strip()))


def _query_fingerprint(query: str) -> Dict[str, Any]:
    encoded = str(query or "").encode("utf-8")
    return {
        "query_sha256": hashlib.sha256(encoded).hexdigest(),
        "query_chars": len(str(query or "")),
    }


def _effective_routes(
    context: Dict[str, Any],
    text_routes: list[str],
    global_constraints: list[str],
) -> tuple[list[str], list[str], str]:
    selected_tools = _unique(context.get("selected_tools") or [])
    intent_override = str(context.get("intent_override") or "").strip()
    route_lock = str(context.get("route_lock") or "").strip()
    use_rag = bool(context.get("use_rag", False))
    use_web = bool(context.get("use_web", False))
    rag_loaded = bool(context.get("rag_loaded", True))
    conflicts: list[str] = []

    if route_lock in _CONTEXT_ROUTE_LOCKS:
        routes = [route_lock]
        source = "deterministic_route_lock"
    elif selected_tools:
        routes = ["web"] if set(selected_tools) == {"search_web"} else ["tool"]
        source = "selected_tools"
    elif intent_override in _SAFE_INTENT_OVERRIDES and intent_override != "custom":
        if intent_override == "learning_plan":
            routes = ["rag"] if use_rag and rag_loaded else ["chat"]
        else:
            routes = list(_MODE_ROUTES.get(intent_override, (intent_override,)))
        source = "intent_override"
    elif use_rag or use_web:
        routes = []
        if use_rag:
            if rag_loaded:
                routes.append("rag")
            else:
                conflicts.append("rag_unavailable")
        if use_web:
            routes.append("web")
        if not routes:
            routes = ["chat"]
        source = "explicit_modes"
    else:
        routes = list(text_routes or ["chat"])
        source = "text_plan"

    constraints = set(global_constraints)
    if route_lock not in _CONTEXT_ROUTE_LOCKS and {"no_network", "knowledge_only"} & constraints:
        if "web" in routes:
            routes = [route for route in routes if route != "web"]
            conflicts.append("web_forbidden_by_query")
        if not routes:
            routes = ["rag"] if rag_loaded and (use_rag or "knowledge_only" in constraints) else ["chat"]

    if int(context.get("multimodal_context_count") or 0) > 0:
        routes.append("multimodal")
    return _unique(routes), _unique(conflicts), source


def resolve_effective_routes(
    context: Dict[str, Any],
    text_routes: list[str],
    global_constraints: list[str],
) -> tuple[list[str], list[str], str]:
    """Apply the same product context authority to any planner proposal."""

    return _effective_routes(context, text_routes, global_constraints)


def build_intent_shadow(
    query: str,
    *,
    enabled: bool,
    request_context: Dict[str, Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Dict[str, Any]:
    """Build a privacy-safe planner observation without changing execution."""

    if not enabled:
        return {}
    started = clock()
    fingerprint = _query_fingerprint(query)
    context = dict(request_context or {})
    intent_override = str(context.get("intent_override") or "").strip()
    route_lock = str(context.get("route_lock") or "").strip()
    safe_context = {
        "use_rag": bool(context.get("use_rag", False)),
        "use_web": bool(context.get("use_web", False)),
        "rag_loaded": bool(context.get("rag_loaded", True)),
        "explicit": bool(context.get("explicit", False)),
        "selected_tool_count": len(_unique(context.get("selected_tools") or [])),
        "intent_override": intent_override if intent_override in _SAFE_INTENT_OVERRIDES else ("other" if intent_override else ""),
        "multimodal_context_count": max(0, int(context.get("multimodal_context_count") or 0)),
        "route_lock": route_lock if route_lock in _CONTEXT_ROUTE_LOCKS else ("other" if route_lock else ""),
    }
    try:
        plan = plan_intents(query)
        intents = [
            {
                "id": item.id,
                "route": item.route,
                "dependencies": list(item.dependencies),
                "constraints": list(item.constraints),
                "parallelizable": bool(item.parallelizable),
                "requires_confirmation": bool(item.requires_confirmation),
                "needs_context": bool(item.needs_context),
            }
            for item in plan.intents
        ]
        text_routes = _unique(item["route"] for item in intents)
        effective_routes, context_conflicts, route_decision_source = _effective_routes(
            context,
            text_routes,
            list(plan.global_constraints),
        )
        multimodal_resolves_reference = bool(safe_context["multimodal_context_count"]) and any(
            bool(item.get("needs_context")) for item in intents
        )
        return {
            "schema_version": "intent-shadow-v2",
            "enabled": True,
            "planner_status": "ok",
            **fingerprint,
            "request_context": safe_context,
            "parse_method": plan.parse_method,
            "is_compound": bool(plan.is_compound),
            "needs_clarification": bool(plan.needs_clarification),
            "effective_needs_clarification": bool(plan.needs_clarification and not multimodal_resolves_reference),
            "global_constraints": list(plan.global_constraints),
            "warnings": list(plan.warnings),
            "planned_intent_count": len(intents),
            "planned_routes": text_routes,
            "effective_planned_routes": effective_routes,
            "context_conflicts": context_conflicts,
            "route_decision_source": route_decision_source,
            "intents": intents,
            "planner_duration_ms": max(0, round((clock() - started) * 1000, 3)),
        }
    except Exception as exc:
        return {
            "schema_version": "intent-shadow-v2",
            "enabled": True,
            "planner_status": "error",
            **fingerprint,
            "request_context": safe_context,
            "planner_duration_ms": max(0, round((clock() - started) * 1000, 3)),
            "error_type": type(exc).__name__,
        }


def finalize_intent_shadow(shadow: Dict[str, Any], actual_mode: str) -> Dict[str, Any]:
    if not shadow:
        return {}
    result = dict(shadow)
    mode = str(actual_mode or "chat").strip() or "chat"
    request_context = result.get("request_context") if isinstance(result.get("request_context"), dict) else {}
    if mode == "learning_plan":
        actual_routes = ["rag"] if request_context.get("use_rag") else ["chat"]
    else:
        actual_routes = list(_MODE_ROUTES.get(mode, (mode,)))
    if int(request_context.get("multimodal_context_count") or 0) > 0:
        actual_routes.append("multimodal")
    planned_routes = _unique(result.get("effective_planned_routes") or result.get("planned_routes") or [])
    actual_routes = _unique(actual_routes)
    if mode == "clarify":
        comparison = "match" if bool(
            result.get("effective_needs_clarification", result.get("needs_clarification"))
        ) else "mismatch"
        route_coverage = 1.0 if comparison == "match" else 0.0
    elif result.get("planner_status") != "ok" or not planned_routes:
        comparison = "unavailable"
        route_coverage = 0.0
    else:
        overlap = set(planned_routes) & set(actual_routes)
        route_coverage = len(overlap) / len(set(planned_routes))
        if set(planned_routes) == set(actual_routes):
            comparison = "match"
        elif overlap:
            comparison = "partial"
        else:
            comparison = "mismatch"
    result.update({
        "actual_mode": mode,
        "actual_routes": actual_routes,
        "route_comparison": comparison,
        "planned_route_coverage": round(route_coverage, 4),
    })
    return result


__all__ = ["build_intent_shadow", "finalize_intent_shadow", "resolve_effective_routes"]
