"""Deterministic query variants for candidate acquisition.

The v2 low-ceiling review shows many Chinese questions point to English docs.
These rules keep important code/API tokens, then add concise English retrieval
phrases for common technical intents. They are intentionally deterministic so
benchmark runs are reproducible and do not require an LLM.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Mapping


TECH_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.:/#-]{1,}|\+\=|--[A-Za-z0-9-]+")


PHRASE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("csv", "邀请"), "invite members via CSV file organization"),
    (("成员", "邀请"), "invite members organization team members"),
    (("docker", "组织"), "Docker organization members invite"),
    (("自定义字段",), "dynamic field custom field schema"),
    (("集合", "加载"), "collection load state loading progress"),
    (("加载状态",), "get load state loading progress"),
    (("插入", "字段"), "insert entities dynamic field"),
    (("写入", "字段"), "insert entities dynamic field"),
    (("python sdk",), "Python SDK client API"),
    (("标准输入输出",), "stdio transport server"),
    (("stdio",), "stdio transport server"),
    (("mcp", "服务器"), "MCP server stdio transport"),
    (("go语言",), "Go language golang"),
    (("卷", "导入"), "import volume existing data"),
    (("已有数据",), "existing data import migrate"),
    (("基础检索器",), "base retriever custom retriever"),
    (("扩展", "检索器"), "extend base retriever custom retriever"),
    (("配置",), "configuration config settings"),
    (("错误",), "error troubleshooting failure"),
    (("失败",), "failure troubleshooting error"),
    (("排查",), "troubleshooting diagnose debug"),
    (("指标",), "metrics monitoring latency"),
    (("延迟",), "latency metric monitoring"),
    (("监控",), "monitoring metrics observability"),
)


QUERY_TYPE_HINTS = {
    "procedural": "how to steps guide example",
    "troubleshooting": "troubleshooting error fix diagnose",
    "comparative": "compare difference versus tradeoff",
    "factual": "reference API option meaning",
}

PROCEDURAL_MARKERS = (
    "如何",
    "怎么",
    "怎样",
    "步骤",
    "配置",
    "安装",
    "启动",
    "创建",
    "导入",
    "邀请",
    "使用",
    "通过",
    "设置",
    "how to",
)

TROUBLESHOOTING_MARKERS = (
    "报错",
    "错误",
    "失败",
    "不能",
    "无法",
    "异常",
    "超时",
    "排查",
    "为什么",
    "error",
    "fail",
    "fix",
)


def build_query_variants(
    query: str,
    *,
    query_type: str = "",
    max_variants: int = 3,
    enable_routes: bool = False,
) -> List[str]:
    """Return deterministic query variants, excluding the original query."""
    normalized_query = _normalize_space(query)
    if not normalized_query or max_variants <= 0:
        return []

    variants: list[str] = []
    technical_terms = _extract_technical_terms(normalized_query)
    phrase_terms = _matched_phrase_terms(normalized_query)
    resolved_type = infer_query_type(normalized_query, query_type=query_type)
    type_hint = QUERY_TYPE_HINTS.get(resolved_type, "")

    if technical_terms or phrase_terms:
        variants.append(_join_unique([*technical_terms, *phrase_terms]))

    if type_hint and (technical_terms or phrase_terms):
        variants.append(_join_unique([*technical_terms, type_hint, *phrase_terms[:2]]))
    elif type_hint:
        variants.append(type_hint)

    symbol_variant = _symbol_api_variant(normalized_query, technical_terms)
    if symbol_variant:
        variants.append(symbol_variant)

    if enable_routes:
        variants.extend(_route_variants(resolved_type, technical_terms, phrase_terms))

    return _dedupe_preserve_order(
        variant
        for variant in variants
        if _normalize_space(variant).lower() != normalized_query.lower()
    )[:max_variants]


def build_query_variant_map(
    queries: Iterable[Mapping],
    *,
    max_variants: int = 3,
    enable_routes: bool = False,
) -> dict[str, list[str]]:
    """Build a query-text keyed variant map compatible with QueryRewriteRetriever."""
    result: dict[str, list[str]] = {}
    for query in queries:
        query_text = str(query.get("query", ""))
        variants = build_query_variants(
            query_text,
            query_type=str(query.get("query_type", "")),
            max_variants=max_variants,
            enable_routes=enable_routes,
        )
        if variants:
            result[query_text] = variants
    return result


def merge_query_expansions(*maps: Mapping[str, Iterable[str]] | None) -> dict[str, list[str]]:
    """Merge rewrite/variant maps while preserving per-query order."""
    merged: dict[str, list[str]] = {}
    for expansion_map in maps:
        if not expansion_map:
            continue
        for query, expansions in expansion_map.items():
            values = merged.setdefault(query, [])
            values.extend(str(item) for item in expansions)
    return {
        query: _dedupe_preserve_order(expansions)
        for query, expansions in merged.items()
        if _dedupe_preserve_order(expansions)
    }


def _extract_technical_terms(query: str) -> list[str]:
    terms = [match.group(0) for match in TECH_TOKEN_RE.finditer(query)]
    return _dedupe_preserve_order(terms)


def infer_query_type(query: str, *, query_type: str = "") -> str:
    explicit = (query_type or "").strip().lower()
    if explicit:
        return explicit
    lowered = query.lower()
    if any(marker in lowered for marker in TROUBLESHOOTING_MARKERS):
        return "troubleshooting"
    if any(marker in lowered for marker in PROCEDURAL_MARKERS):
        return "procedural"
    return ""


def _route_variants(
    query_type: str,
    technical_terms: list[str],
    phrase_terms: list[str],
) -> list[str]:
    core_terms = [*technical_terms, *phrase_terms[:4]]
    if query_type == "procedural":
        return [
            _join_unique([*core_terms, "step by step guide tutorial example"]),
            _join_unique([*technical_terms, "configuration usage create enable command"]),
            _join_unique([*technical_terms, "documentation how-to source path title"]),
        ]
    if query_type == "troubleshooting":
        return [
            _join_unique([*core_terms, "troubleshooting root cause fix solution"]),
            _join_unique([*technical_terms, "error message exception failure diagnose"]),
            _join_unique([*technical_terms, "known issue workaround debug logs"]),
        ]
    return []


def _matched_phrase_terms(query: str) -> list[str]:
    lowered = query.lower()
    terms: list[str] = []
    for needles, expansion in PHRASE_RULES:
        if all(needle.lower() in lowered for needle in needles):
            terms.extend(expansion.split())
    return _dedupe_preserve_order(terms)


def _symbol_api_variant(query: str, technical_terms: list[str]) -> str:
    api_terms = [
        term
        for term in technical_terms
        if any(char in term for char in "._:/#-") or term.isupper()
    ]
    if "+=" in query:
        api_terms.append("+=")
    if not api_terms:
        return ""
    return _join_unique([*api_terms, "API reference example"])


def _join_unique(items: Iterable[str]) -> str:
    return " ".join(_dedupe_preserve_order(_split_terms(items)))


def _split_terms(items: Iterable[str]) -> Iterable[str]:
    for item in items:
        for token in str(item).split():
            yield token


def _normalize_space(value: str) -> str:
    return " ".join(str(value).split())


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    deduped = []
    for item in items:
        normalized = _normalize_space(str(item))
        key = normalized.lower()
        if not normalized or key in seen:
            continue
        seen.add(key)
        deduped.append(normalized)
    return deduped
