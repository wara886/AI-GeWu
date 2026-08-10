from __future__ import annotations

from types import SimpleNamespace

from internal.agent.agent import ChatOptions, UnifiedAgent
from internal.agent.intent_contract import (
    CAPABILITY_CATALOG,
    CAPABILITY_ROUTES,
    CONTRACT_FAILURE_CODES,
    CONTEXT_ROUTE_LOCKS,
    PLANNER_ROUTES,
    ROUTES,
    SAFE_INTENT_OVERRIDES,
    classify_contract_failure,
    contract_repair_instruction,
    routes_for_mode,
    validate_capability_registry,
)
from internal.agent.intent_router import classify_intent
from internal.agent.hybrid_intent_shadow import PLANNER_RESPONSE_SCHEMA, PLANNER_ROUTE_GUIDANCE


def test_capability_registry_is_the_single_route_taxonomy():
    assert ROUTES == frozenset(CAPABILITY_ROUTES)
    assert CONTEXT_ROUTE_LOCKS == ROUTES
    assert "subagents" in ROUTES
    assert "subagents" not in PLANNER_ROUTES
    assert routes_for_mode("hybrid") == ["rag", "web"]
    assert routes_for_mode("react") == ["tool"]
    assert routes_for_mode("subagents") == ["subagents"]
    assert {"chat", "rag", "web", "tool", "skill"} <= SAFE_INTENT_OVERRIDES
    assert validate_capability_registry() == []


def test_capability_registry_exposes_hierarchical_and_channel_specific_contracts():
    assert len(CAPABILITY_CATALOG) == len(CAPABILITY_ROUTES)
    assert {item["name"] for item in CAPABILITY_CATALOG} == set(CAPABILITY_ROUTES)
    assert all(item["request_kinds"] for item in CAPABILITY_CATALOG)
    assert all(item["domain"] for item in CAPABILITY_CATALOG)
    assert all(item["definition"] and item["exclusions"] for item in CAPABILITY_CATALOG)
    assert all(item["embedding_text"] and item["planner_description"] for item in CAPABILITY_CATALOG)
    assert CAPABILITY_ROUTES["tool"].risk_class == "high_risk"
    assert CAPABILITY_ROUTES["rag"].required_slots == ("retrieval_query",)
    assert "rag" in CAPABILITY_ROUTES["chat"].confusable_with


def test_hybrid_planner_schema_and_prompt_are_derived_from_registry():
    route_schema = PLANNER_RESPONSE_SCHEMA["properties"]["plans"]["items"]["properties"]["intents"]["items"]["properties"]["route"]
    assert route_schema["enum"] == sorted(PLANNER_ROUTES)
    for route in PLANNER_ROUTES:
        assert f"- {route}: {CAPABILITY_ROUTES[route].planner_description}" in PLANNER_ROUTE_GUIDANCE


def test_contract_failure_taxonomy_returns_stable_query_free_repair_instructions():
    examples = {
        "response is not JSON: private payload": "contract_json_syntax",
        "i1 source quote is not present in query": "contract_source_quotes",
        "intent IDs must be sequential i1..iN": "contract_intent_ids",
        "i2 dependency must point to an earlier intent": "contract_dependencies",
        "guard predicate must be a bounded symbolic label": "contract_guards",
        "i2 violates deterministic confirmation floor": "contract_confirmation",
        "plan.global_constraints contains unsupported values": "contract_constraints",
        "i1 has unsupported route": "contract_routes",
        "allow safety action requires empty safety_reasons": "contract_safety",
        "plan keys mismatch": "contract_object_shape",
        "plan.needs_clarification must be boolean": "contract_scalar_type",
    }
    for message, expected in examples.items():
        assert classify_contract_failure(message) == expected
        instruction = contract_repair_instruction(message)
        assert instruction.startswith(f"{expected}:")
        assert "private payload" not in instruction
    assert set(examples.values()) <= CONTRACT_FAILURE_CODES


def test_single_transaction_schema_constrains_plan_and_intent_identifiers():
    plans = PLANNER_RESPONSE_SCHEMA["properties"]["plans"]
    plan = plans["items"]
    intent = plan["properties"]["intents"]["items"]
    guard = plan["properties"]["guards"]["items"]

    assert plans["maxItems"] == 1
    assert plan["properties"]["plan_key"]["enum"] == ["p1"]
    assert intent["properties"]["id"]["enum"] == [f"i{index}" for index in range(1, 9)]
    assert intent["properties"]["source_quotes"]["items"]["minLength"] == 1
    assert guard["properties"]["predicate"]["maxLength"] == 64


def test_complete_action_request_is_not_over_clarified():
    result = classify_intent(
        "帮我处理这段报错日志，定位根因并给出修复建议：Connection refused on port 5432",
        rag_loaded=True,
    )

    assert result.need_clarification is False
    assert result.intent == "chat"


def test_unresolved_action_request_still_requires_clarification():
    result = classify_intent("帮我处理这个", rag_loaded=True)

    assert result.need_clarification is True
    assert result.intent == "clarify"
    assert "action" in result.reason


def test_active_attachment_context_prevents_generic_clarification():
    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent._priority_direct_tools = lambda _query: {}
    agent._should_auto_use_rag = lambda _query, _opts: False
    agent._is_learning_plan_request = lambda _query: False
    agent._infer_recent_learning_topic = lambda _query: ""
    agent.rag = SimpleNamespace(loaded=False)
    agent.skillhub = SimpleNamespace(active_instructions=lambda *_args, **_kwargs: [])

    result = agent._maybe_clarify_intent(
        "帮我分析这张图",
        ChatOptions(multimodal_context=[{"attachment_id": "image-1"}]),
    )

    assert result == {}


def test_ambiguous_multi_attachment_reference_still_clarifies():
    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent._priority_direct_tools = lambda _query: {}
    agent._should_auto_use_rag = lambda _query, _opts: False
    agent._is_learning_plan_request = lambda _query: False
    agent._infer_recent_learning_topic = lambda _query: ""
    agent.rag = SimpleNamespace(loaded=False)
    agent.skillhub = SimpleNamespace(active_instructions=lambda *_args, **_kwargs: [])

    result = agent._maybe_clarify_intent(
        "帮我分析它",
        ChatOptions(multimodal_context=[
            {"attachment_id": "image-1", "kind": "image"},
            {"attachment_id": "image-2", "kind": "image"},
        ]),
    )

    assert result["intent"] == "clarify"
    assert result["need_clarification"] is True


def test_single_matching_image_resolves_reference_among_other_files():
    contexts = [
        {"attachment_id": "image-1", "kind": "image"},
        {"attachment_id": "doc-1", "kind": "document"},
    ]

    assert UnifiedAgent._active_context_resolves_query("分析这张图", contexts) is True
    assert UnifiedAgent._active_context_resolves_query("分析这个文件", contexts) is False


def test_unavailable_selected_tool_returns_explicit_unsupported_result():
    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent._available_tool_map = lambda: {"get_time": object()}

    result = agent._unknown_selected_tool_intent(
        ChatOptions(selected_tools=["missing_tool"], explicit=True),
    )

    assert result["intent"] == "unsupported"
    assert result["status"] == "unsupported"
    assert result["reason"] == "selected_tool_unavailable"
    assert result["need_clarification"] is True
    assert "`missing_tool`" in result["message"]


def test_available_selected_tool_keeps_existing_fast_path():
    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent._available_tool_map = lambda: {"get_time": object()}

    assert agent._unknown_selected_tool_intent(
        ChatOptions(selected_tools=["get_time"], explicit=True),
    ) == {}
