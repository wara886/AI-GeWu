"""Deterministic query variants for product RAG diagnostics.

These rules mirror the benchmark-side candidate acquisition experiments. They
stay behind explicit config because v2.4 showed broad routes can hurt default
ranking quality.
"""

from __future__ import annotations

import re
from typing import Iterable, List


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


def build_query_variants(query: str, *, max_variants: int = 3, enable_routes: bool = False) -> List[str]:
    """Return deterministic variants excluding the original query."""
    normalized_query = _normalize_space(query)
    if not normalized_query or max_variants <= 0:
        return []

    variants: list[str] = []
    technical_terms = _extract_technical_terms(normalized_query)
    phrase_terms = _matched_phrase_terms(normalized_query)
    query_type = infer_query_type(normalized_query)
    type_hint = QUERY_TYPE_HINTS.get(query_type, "")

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
        variants.extend(_route_variants(query_type, technical_terms, phrase_terms))

    return _dedupe_preserve_order(
        variant
        for variant in variants
        if _normalize_space(variant).lower() != normalized_query.lower()
    )[:max_variants]


def infer_query_type(query: str) -> str:
    lowered = (query or "").lower()
    if any(marker in lowered for marker in TROUBLESHOOTING_MARKERS):
        return "troubleshooting"
    if any(marker in lowered for marker in PROCEDURAL_MARKERS):
        return "procedural"
    return ""


def _route_variants(query_type: str, technical_terms: list[str], phrase_terms: list[str]) -> list[str]:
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


def _extract_technical_terms(query: str) -> list[str]:
    return _dedupe_preserve_order(match.group(0) for match in TECH_TOKEN_RE.finditer(query))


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
        text = _normalize_space(str(item))
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            deduped.append(text)
    return deduped
