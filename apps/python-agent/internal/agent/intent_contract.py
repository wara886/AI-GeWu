from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Tuple


REQUEST_KINDS = frozenset({"conversation", "retrieval", "action", "planning"})
CAPABILITY_DOMAINS = frozenset({
    "conversation",
    "execution",
    "knowledge",
    "media",
    "orchestration",
    "personalization",
    "workflow",
})
RISK_CLASSES = frozenset({"read_only", "reversible_side_effect", "high_risk"})
CONTRACT_FAILURE_CODES = frozenset({
    "contract_confirmation",
    "contract_constraints",
    "contract_dependencies",
    "contract_generic",
    "contract_guards",
    "contract_intent_ids",
    "contract_json_syntax",
    "contract_object_shape",
    "contract_routes",
    "contract_safety",
    "contract_scalar_type",
    "contract_source_quotes",
})

_CONTRACT_FAILURE_PATTERNS = (
    ("contract_json_syntax", ("not json", "response is not json")),
    ("contract_source_quotes", ("source quote", "source_quotes")),
    ("contract_intent_ids", ("intent ids", "sequential i1", "ids must be sequential")),
    ("contract_dependencies", ("dependency", "dependencies")),
    ("contract_guards", ("guard", "predicate", "on_false")),
    ("contract_confirmation", ("confirmation", "requires_confirmation")),
    ("contract_constraints", ("constraint", "global_constraints")),
    ("contract_routes", ("unsupported route", ".route")),
    ("contract_safety", ("safety", "refusal", "refusing")),
    (
        "contract_object_shape",
        (
            "keys mismatch",
            "plan count",
            "plan_key",
            "plans must contain",
            "plans must be an array",
            "omitted one or more plan keys",
        ),
    ),
    (
        "contract_scalar_type",
        ("must be boolean", "must be a non-empty string", "must be an array"),
    ),
)

_CONTRACT_REPAIR_INSTRUCTIONS = {
    "contract_json_syntax": (
        "contract_json_syntax: return exactly one complete JSON object with no prose, "
        "Markdown fence, prefix, or suffix"
    ),
    "contract_source_quotes": (
        "contract_source_quotes: every source_quotes value must be an exact non-empty "
        "substring copied from the query, listed in task order; never paraphrase it"
    ),
    "contract_intent_ids": (
        "contract_intent_ids: renumber intents exactly i1, i2, ... with no gaps or duplicates"
    ),
    "contract_dependencies": (
        "contract_dependencies: use only unique earlier intent IDs as dependencies and keep "
        "the graph acyclic"
    ),
    "contract_guards": (
        "contract_guards: every explicit condition needs one earlier-to-later dependency and "
        "one complete Guard with a bounded snake_case predicate"
    ),
    "contract_confirmation": (
        "contract_confirmation: requires_confirmation must be boolean and true for every "
        "requested consequential side effect unless the task is explicitly a dry run"
    ),
    "contract_constraints": (
        "contract_constraints: use only allowed constraint enum values, without duplicates, "
        "and keep output formats node-local"
    ),
    "contract_routes": (
        "contract_routes: use exactly one allowed route enum value for every intent"
    ),
    "contract_safety": (
        "contract_safety: use allow with no reasons, or partial_refuse/refuse with at least "
        "one allowed safety reason"
    ),
    "contract_object_shape": (
        "contract_object_shape: regenerate the complete response with exactly the required "
        "root, plan, intent, and Guard keys and no additional keys"
    ),
    "contract_scalar_type": (
        "contract_scalar_type: return every required scalar and array with the exact schema type; "
        "never use null or placeholder values"
    ),
    "contract_generic": (
        "contract_generic: regenerate the complete response against the full schema and policy"
    ),
}


@dataclass(frozen=True)
class CapabilityRoute:
    name: str
    execution_modes: Tuple[str, ...]
    request_kinds: Tuple[str, ...]
    domain: str
    definition: str
    exclusions: Tuple[str, ...]
    confusable_with: Tuple[str, ...]
    embedding_phrases: Tuple[str, ...]
    planner_description: str
    required_slots: Tuple[str, ...] = ()
    risk_class: str = "read_only"
    side_effect_capable: bool = False
    planner_enabled: bool = True

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "request_kinds": list(self.request_kinds),
            "domain": self.domain,
            "definition": self.definition,
            "exclusions": list(self.exclusions),
            "confusable_with": list(self.confusable_with),
            "required_slots": list(self.required_slots),
            "risk_class": self.risk_class,
            "side_effect_capable": self.side_effect_capable,
            "planner_enabled": self.planner_enabled,
            "embedding_text": " ".join(self.embedding_phrases),
            "planner_description": self.planner_description,
        }


CAPABILITY_ROUTES: Dict[str, CapabilityRoute] = {
    "chat": CapabilityRoute(
        "chat",
        ("chat", "learning_plan"),
        ("conversation", "planning"),
        "conversation",
        "Explain, compare, synthesize, write, calculate, or discuss without external retrieval or execution.",
        ("Do not use for explicit private-document retrieval, current public facts, or executable actions.",),
        ("rag", "web", "tool"),
        ("解释", "比较", "分析", "总结", "写作", "讨论", "学习计划", "怎么算"),
        "Use chat for explanation, synthesis, comparison, writing, planning, and calculations from supplied context.",
    ),
    "rag": CapabilityRoute(
        "rag",
        ("rag",),
        ("retrieval",),
        "knowledge",
        "Retrieve evidence from the private knowledge base, uploaded documents, or selected internal materials.",
        ("Do not use for current public information unless the user also requests web verification.",),
        ("chat", "web", "multimodal"),
        ("知识库", "文档", "资料", "附件", "论文库", "基于我的文件", "内部材料"),
        "Use rag only when the request depends on private knowledge, uploaded documents, or internal materials.",
        required_slots=("retrieval_query",),
    ),
    "web": CapabilityRoute(
        "web",
        ("web",),
        ("retrieval",),
        "knowledge",
        "Retrieve current public information or verify a fact against online first-party sources.",
        ("Do not use for purely private documents or timeless explanation that needs no fresh evidence.",),
        ("chat", "rag"),
        ("联网", "搜索", "最新", "实时", "官网", "官方公告", "核实", "在线查询"),
        "Use web for current public information, explicit online search, or first-party verification.",
        required_slots=("search_query",),
    ),
    "tool": CapabilityRoute(
        "tool",
        ("tool", "react"),
        ("action", "retrieval"),
        "execution",
        "Invoke a deterministic utility, MCP capability, command, or external action.",
        ("Explaining how a tool works is chat; naming an unavailable tool is unsupported, not an invented action.",),
        ("chat", "skill", "web"),
        ("执行", "运行", "调用工具", "MCP", "命令", "天气", "现在几点", "下载"),
        "Use tool for an explicit deterministic utility, MCP call, command, or external action; explanation alone is chat.",
        required_slots=("tool_or_action",),
        risk_class="high_risk",
        side_effect_capable=True,
    ),
    "skill": CapabilityRoute(
        "skill",
        ("skill",),
        ("action", "planning"),
        "workflow",
        "Run a named or strongly matched reusable workflow with a bounded lifecycle.",
        ("A generic one-step tool call is tool; ordinary analysis without a matched workflow is chat.",),
        ("chat", "tool", "subagents"),
        ("Skill", "工作流", "论文日报", "论文筛选", "研究流程", "复现检查"),
        "Use skill for a named or strongly matched reusable workflow, keeping post-processing as dependent chat when needed.",
        required_slots=("skill_id",),
        risk_class="reversible_side_effect",
        side_effect_capable=True,
    ),
    "memory": CapabilityRoute(
        "memory",
        ("memory",),
        ("action",),
        "personalization",
        "Store, update, or intentionally recall an owner-scoped preference or fact across turns.",
        ("Conversation history needed only for the current answer is context, not a durable memory write.",),
        ("chat",),
        ("记住", "帮我记", "偏好", "以后都", "我喜欢", "我叫", "忘掉"),
        "Use memory only for an explicit durable preference or fact operation scoped to the current owner.",
        required_slots=("memory_fact_or_key",),
        risk_class="reversible_side_effect",
        side_effect_capable=True,
    ),
    "multimodal": CapabilityRoute(
        "multimodal",
        ("multimodal",),
        ("retrieval",),
        "media",
        "Inspect an image, audio clip, video, scan, or other media attachment.",
        ("Parsed text documents belong to rag unless visual or acoustic inspection is required.",),
        ("rag", "chat"),
        ("图片", "截图", "看图", "音频", "录音", "视频", "扫描件", "识别画面"),
        "Use multimodal when the answer requires visual, acoustic, or video inspection of active media.",
        required_slots=("active_media",),
    ),
    "subagents": CapabilityRoute(
        "subagents",
        ("subagents",),
        ("planning", "action"),
        "orchestration",
        "Coordinate bounded delegated work that can be split into independent specialist tasks.",
        ("Do not delegate a single direct request or use subagents as a generic answer route.",),
        ("chat", "skill"),
        ("子Agent", "并行调研", "分工", "委派", "多个Agent", "分别处理"),
        "Use subagents only for explicit bounded delegation with independent subtasks.",
        risk_class="reversible_side_effect",
        side_effect_capable=True,
        planner_enabled=False,
    ),
}

ROUTES = frozenset(CAPABILITY_ROUTES)
PLANNER_ROUTES = frozenset(
    name for name, capability in CAPABILITY_ROUTES.items() if capability.planner_enabled
)

MODE_ROUTES = {
    "chat": ("chat",),
    "learning_plan": ("chat",),
    "rag": ("rag",),
    "web": ("web",),
    "hybrid": ("rag", "web"),
    "tool": ("tool",),
    "react": ("tool",),
    "skill": ("skill",),
    "memory": ("memory",),
    "multimodal": ("multimodal",),
    "subagents": ("subagents",),
}

CONTEXT_ROUTE_LOCKS = ROUTES

CAPABILITY_CATALOG = tuple(
    capability.to_public_dict()
    for capability in CAPABILITY_ROUTES.values()
)

SAFE_INTENT_OVERRIDES = frozenset({
    "chat",
    "rag",
    "web",
    "hybrid",
    "tool",
    "skill",
    "subagents",
    "learning_plan",
    "custom",
})


def routes_for_mode(mode: str) -> list[str]:
    normalized = str(mode or "chat").strip() or "chat"
    return list(MODE_ROUTES.get(normalized, (normalized,)))


def normalize_routes(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(
        str(value or "").strip()
        for value in values
        if str(value or "").strip()
    ))


def classify_contract_failure(error: BaseException | str) -> str:
    explicit = str(getattr(error, "reason_code", "") or "")
    if explicit in CONTRACT_FAILURE_CODES:
        return explicit
    message = str(error or "").casefold()
    for reason_code, markers in _CONTRACT_FAILURE_PATTERNS:
        if any(marker in message for marker in markers):
            return reason_code
    return "contract_generic"


def contract_repair_instruction(error: BaseException | str) -> str:
    return _CONTRACT_REPAIR_INSTRUCTIONS[classify_contract_failure(error)]


def validate_capability_registry() -> list[str]:
    errors: list[str] = []
    for key, capability in CAPABILITY_ROUTES.items():
        if key != capability.name:
            errors.append(f"{key}: name mismatch")
        if not capability.definition.strip() or not capability.planner_description.strip():
            errors.append(f"{key}: missing description")
        if not capability.embedding_phrases:
            errors.append(f"{key}: missing embedding phrases")
        if set(capability.request_kinds) - REQUEST_KINDS:
            errors.append(f"{key}: unsupported request kind")
        if capability.domain not in CAPABILITY_DOMAINS:
            errors.append(f"{key}: unsupported domain")
        if capability.risk_class not in RISK_CLASSES:
            errors.append(f"{key}: unsupported risk class")
        if set(capability.confusable_with) - ROUTES:
            errors.append(f"{key}: unknown confusable route")
        if key in capability.confusable_with:
            errors.append(f"{key}: self-confusable route")
        if capability.side_effect_capable and capability.risk_class == "read_only":
            errors.append(f"{key}: side-effect route marked read-only")
    return errors


__all__ = [
    "CAPABILITY_CATALOG",
    "CAPABILITY_DOMAINS",
    "CAPABILITY_ROUTES",
    "CONTRACT_FAILURE_CODES",
    "CONTEXT_ROUTE_LOCKS",
    "MODE_ROUTES",
    "PLANNER_ROUTES",
    "ROUTES",
    "REQUEST_KINDS",
    "RISK_CLASSES",
    "SAFE_INTENT_OVERRIDES",
    "classify_contract_failure",
    "contract_repair_instruction",
    "normalize_routes",
    "routes_for_mode",
    "validate_capability_registry",
]
