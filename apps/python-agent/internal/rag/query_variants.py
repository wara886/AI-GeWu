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
    (("非成像光学",), "non-imaging optics nonimaging optics"),
    (("复合抛物面聚光器",), "CPC Compound Parabolic Concentrator"),
    (("接收半角",), "acceptance half-angle acceptance angle"),
    (("接收角",), "acceptance angle acceptance half-angle"),
    (("聚光比",), "concentration ratio optical concentrator"),
    (("光学扩展量",), "etendue optical invariant"),
    (("光学展度",), "etendue optical invariant"),
    (("csv", "邀请"), "invite members via CSV file organization"),
    (("成员", "邀请"), "invite members organization team members"),
    (("docker", "组织"), "Docker organization members invite"),
    (("自定义字段",), "dynamic field custom field schema enable_dynamic_field $meta extra fields"),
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
    (("基础检索器",), "BasePGRetriever base retriever custom retriever subclass customization"),
    (("扩展", "检索器"), "extend base retriever custom retriever"),
    (("类型断言",), "Go type assertion comma ok idiom v ok x.(T) panic"),
    (("同步原语",), "Go memory model synchronization primitives Mutex RWMutex happens-before guarantee"),
    (("互斥锁", "读写锁"), "Go sync Mutex RWMutex memory model synchronizes-before guarantee"),
    (("常量值", "类型参数"), "Go specification constant converted to type parameter non-constant value type argument"),
    (("二元运算符", "逻辑或"), "Cypher chains of binary operators OR associative associativity left-to-right operator tree"),
    (("远程构建器", "默认"), "docker buildx create --use --driver cloud remote builder default"),
    (("多平台", "构建器"), "docker buildx create --use --driver cloud multi-platform builder"),
    (("配置",), "configuration config settings"),
    (("错误",), "error troubleshooting failure"),
    (("失败",), "failure troubleshooting error"),
    (("排查",), "troubleshooting diagnose debug"),
    (("指标",), "metrics monitoring latency"),
    (("延迟",), "latency metric monitoring"),
    (("监控",), "monitoring metrics observability"),
)

RERANK_SAFE_PHRASE_NEEDLES: tuple[tuple[str, ...], ...] = (
    ("非成像光学",), ("复合抛物面聚光器",), ("接收半角",), ("接收角",),
    ("聚光比",), ("光学扩展量",), ("光学展度",), ("csv", "邀请"),
    ("成员", "邀请"), ("docker", "组织"), ("自定义字段",),
    ("集合", "加载"), ("加载状态",), ("插入", "字段"), ("写入", "字段"),
    ("标准输入输出",), ("stdio",), ("mcp", "服务器"), ("卷", "导入"),
    ("已有数据",), ("基础检索器",), ("扩展", "检索器"), ("类型断言",),
    ("同步原语",), ("互斥锁", "读写锁"), ("常量值", "类型参数"),
    ("二元运算符", "逻辑或"), ("远程构建器", "默认"), ("多平台", "构建器"),
)

# Short identifiers and bilingual domain terminology need deterministic
# expansion before embedding search.  LLM-only rewriting is too slow for the
# common path and short acronyms such as CPC are easily confused with CPU/CIP.
# Rules deliberately use token/phrase boundaries and stay small: the original
# query is always retained and at most two additional queries are emitted.
GLOSSARY_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    ((r"(?<![a-z0-9])cpc(?![a-z0-9])",),
     "CPC Compound Parabolic Concentrator 复合抛物面聚光器 non-imaging optics 非成像光学"),
    ((r"compound\s+parabolic\s+concentrator",),
     "CPC Compound Parabolic Concentrator 复合抛物面聚光器 non-imaging optics 非成像光学"),
    ((r"non[-\s]?imaging\s+optics",), "non-imaging optics 非成像光学"),
    ((r"(?<![a-z0-9])brdf(?![a-z0-9])",),
     "BRDF bidirectional reflectance distribution function 双向反射分布函数"),
    ((r"(?<![a-z0-9])rag(?![a-z0-9])",),
     "RAG retrieval augmented generation 检索增强生成"),
    ((r"(?<![a-z0-9])mcp(?![a-z0-9])",),
     "MCP Model Context Protocol 模型上下文协议"),
    ((r"(?<![a-z0-9])k8s(?![a-z0-9])",), "K8s Kubernetes 容器编排"),
    ((r"(?<![a-z0-9])diskann(?![a-z0-9])",),
     "DISKANN on-disk index disk-based vector search enableDisk storage optimization tuning NVMe SSD"),
    ((r"(?<![a-z0-9])di(?![a-z0-9])", r"依赖注入|dependency\s+injection"),
     "DI dependency injection 依赖注入"),
    ((r"知识图谱|knowledge\s+graph",), "knowledge graph 知识图谱 Neo4j Cypher"),
    ((r"向量检索|向量搜索|vector\s+search",), "vector search 向量检索 embedding ANN"),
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

    variants: list[str] = _question_facets(normalized_query)
    technical_terms = _extract_technical_terms(normalized_query)
    phrase_terms = _matched_phrase_terms(normalized_query)
    glossary_terms = _matched_glossary_terms(normalized_query)
    query_type = infer_query_type(normalized_query)
    type_hint = QUERY_TYPE_HINTS.get(query_type, "")

    if technical_terms or phrase_terms or glossary_terms:
        variants.append(_join_unique([*technical_terms, *glossary_terms, *phrase_terms]))

    if type_hint and (technical_terms or phrase_terms or glossary_terms):
        variants.append(_join_unique([*technical_terms, *glossary_terms, type_hint, *phrase_terms[:4]]))

    symbol_variant = _symbol_api_variant(
        normalized_query,
        technical_terms,
        has_glossary=bool(glossary_terms),
    )
    if symbol_variant:
        variants.append(symbol_variant)

    if enable_routes:
        variants.extend(_route_variants(query_type, technical_terms, phrase_terms))

    return _dedupe_preserve_order(
        variant
        for variant in variants
        if _normalize_space(variant).lower() != normalized_query.lower()
    )[:max_variants]


def has_glossary_match(query: str) -> bool:
    """Return whether a query contains a boundary-safe domain glossary term."""
    return bool(_matched_glossary_terms(_normalize_space(query)))


def has_rerank_query_expansion(query: str) -> bool:
    """Allow only domain-specific hints to alter cross-encoder input."""
    normalized = _normalize_space(query)
    lowered = normalized.lower()
    return bool(
        _matched_glossary_terms(normalized)
        or any(
            all(needle.lower() in lowered for needle in needles)
            for needles in RERANK_SAFE_PHRASE_NEEDLES
        )
    )


def build_rerank_query(
    query: str,
    *,
    mode: str = "original_plus_variants",
    max_variants: int = 2,
) -> str:
    """Build the high-confidence bilingual query consumed by the cross-encoder."""
    normalized_mode = str(mode or "original").strip().lower()
    if normalized_mode == "original":
        return query
    if normalized_mode != "original_plus_variants":
        raise ValueError(f"unsupported rerank query mode: {mode}")
    if not has_rerank_query_expansion(query):
        return query
    variants = build_query_variants(query, max_variants=max(1, int(max_variants or 1)))[:2]
    if not variants:
        return query
    return f"{query}\nRetrieval terminology: {' ; '.join(variants)}"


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


def _matched_glossary_terms(query: str) -> list[str]:
    lowered = query.lower()
    terms: list[str] = []
    for patterns, expansion in GLOSSARY_RULES:
        if all(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in patterns):
            terms.extend(expansion.split())
    return _dedupe_preserve_order(terms)


def _question_facets(query: str) -> list[str]:
    """Split only explicit multi-question punctuation; avoid semantic guessing."""
    parts = [part.strip(" ，,。.!！") for part in re.split(r"[?？；;]+", query)]
    parts = [part for part in parts if len(part) >= 4]
    return parts if len(parts) > 1 else []


def _symbol_api_variant(
    query: str,
    technical_terms: list[str],
    *,
    has_glossary: bool = False,
) -> str:
    api_terms = [
        term
        for term in technical_terms
        if any(char in term for char in "._:/#-") or term.isupper()
    ]
    if "+=" in query:
        api_terms.append("+=")
    if not api_terms:
        return ""
    # Upper-case domain acronyms are not necessarily APIs.  CPC, BRDF, RAG,
    # MCP, K8s and DI already have an explicit glossary expansion above; when
    # such a glossary is the only signal, appending ``API reference example``
    # introduces an unrelated intent and hurts recall precision.  Keep the API
    # variant for real symbols (qualified names, paths, flags, etc.).
    if has_glossary and all(
        term.lower() in {"cpc", "brdf", "rag", "mcp", "k8s", "di", "diskann"}
        for term in api_terms
    ):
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
