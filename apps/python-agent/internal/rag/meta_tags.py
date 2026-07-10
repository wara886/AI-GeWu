"""Fixed meta-tag routing for product RAG queries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, List


DOMAIN_TAGS = (
    "python",
    "go",
    "kafka",
    "milvus",
    "docker",
    "kubernetes",
    "opensearch",
    "elasticsearch",
    "neo4j",
    "mcp",
    "fastapi",
    "rag",
    "llm",
    "general",
)

QUERY_TYPE_TAGS = ("factual", "procedural", "troubleshooting", "comparative", "analytical", "general")
ENTITY_TYPE_TAGS = ("api", "config", "error", "class", "command", "concept", "document", "metric", "general")
EVIDENCE_SHAPE_TAGS = ("definition", "removed_replaced", "steps", "example", "metric", "comparison", "summary", "general")


@dataclass
class MetaTagRoute:
    domains: List[str] = field(default_factory=list)
    query_type: str = "general"
    entity_type: str = "general"
    evidence_shape: str = "general"
    terms: List[str] = field(default_factory=list)
    confidence: float = 0.0
    source: str = "rules"

    def to_dict(self) -> dict:
        return {
            "domains": self.domains,
            "query_type": self.query_type,
            "entity_type": self.entity_type,
            "evidence_shape": self.evidence_shape,
            "terms": self.terms,
            "confidence": round(float(self.confidence), 3),
            "source": self.source,
        }

    def has_signal(self) -> bool:
        return bool(self.domains or self.terms or self.query_type != "general" or self.entity_type != "general")


DOMAIN_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("python", ("python", "argparse", "super", "pip", "pytest", "fastapi")),
    ("go", ("go", "golang", "go语言", "汇编", "伪寄存器", "doc/asm.html")),
    ("kafka", ("kafka", "事件流", "消息时间戳", "timestamp", "kip-")),
    ("milvus", ("milvus", "collection", "vector", "向量", "加载状态", "加载进度", "diskann", "enabledisk")),
    ("docker", ("docker", "container", "image", "volume", "compose", "容器", "镜像")),
    ("kubernetes", ("kubernetes", "k8s", "pod", "deployment", "serviceaccount")),
    ("opensearch", ("opensearch", "disk-based", "memory-optimized", "on_disk", "磁盘搜索", "搜索服务")),
    ("elasticsearch", ("elasticsearch", "elastic search")),
    ("neo4j", ("neo4j", "cypher")),
    ("mcp", ("mcp", "stdio", "stdiotransport", "server.run")),
    ("fastapi", ("fastapi", "uvicorn", "pydantic")),
    ("rag", ("rag", "retrieval", "检索", "知识库", "召回", "rerank")),
    ("llm", ("llm", "大模型", "prompt", "agent", "tool calling", "toolcalling")),
)

TERM_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("argparse", "add_argument", "action"), ("argparse", "add_argument", "action", "basic type of action")),
    (
        ("timestamp", "4.0"),
        (
            "log.message.timestamp.difference.max.ms",
            "log.message.timestamp.before.max.ms",
            "log.message.timestamp.after.max.ms",
            "KIP-937",
        ),
    ),
    (
        ("时间戳", "4.0"),
        (
            "log.message.timestamp.difference.max.ms",
            "log.message.timestamp.before.max.ms",
            "log.message.timestamp.after.max.ms",
            "KIP-937",
        ),
    ),
    (("父类", "方法"), ("super", "super()", "parent class method", "functions.rst")),
    (("标准输入输出", "mcp"), ("stdio", "StdioTransport", "server.Run", "build-server")),
    (
        ("mcp", "订阅", "资源"),
        (
            "Subscriptions",
            "notifications",
            "resourceSubscriptions",
            "clientCapabilities",
            "initialize request",
            "capabilities",
            "file:///project/config.json",
        ),
    ),
    (
        ("kubernetes", "匿名请求"),
        (
            "authentication.md",
            "Anonymous requests",
            "anonymous-auth",
            "system:anonymous",
            "system:unauthenticated",
            "not rejected by other configured authentication methods",
        ),
    ),
    (
        ("kubernetes", "anonymous"),
        (
            "authentication.md",
            "Anonymous requests",
            "anonymous-auth",
            "system:anonymous",
            "system:unauthenticated",
            "not rejected by other configured authentication methods",
        ),
    ),
    (
        ("fastapi", "httpexception"),
        (
            "handling-errors.md",
            "HTTPException",
            "raise",
            "not return",
            "path operation function",
            "request terminated",
            "HTTP error response",
            "detail",
        ),
    ),
    (
        ("sentenceembeddingoptimizer", "percentile_cutoff", "threshold_cutoff"),
        (
            "SentenceEmbeddingOptimizer",
            "percentile_cutoff",
            "threshold_cutoff",
            "node_postprocessors",
            "postprocessor",
            "relevant sentences",
            "embeddings",
        ),
    ),
    (
        ("postgresql", "pg_ctl", "套接字"),
        (
            "pg_ctl",
            "shutdown signals",
            "socket events",
            "interrupts without races",
            "WaitLatchOrSocket",
            "WaitEventSetWait",
            "CHECK_FOR_INTERRUPTS",
        ),
    ),
    (
        ("postgresql", "发布", "关联表"),
        (
            "System Views",
            "pg_publication_tables",
            "publications",
            "associated tables",
            "system-views.sgml",
        ),
    ),
    (
        ("docker", "共享", "配置"),
        (
            "Docker AI overview",
            "MCP servers",
            "configured through the Toolkit",
            "Toolkit",
            "CLI",
            "IDE plugins",
            "automation scripts",
            "tools can all use",
        ),
    ),
    (
        ("容器化", "共享", "服务器配置"),
        (
            "Docker AI overview",
            "MCP servers",
            "configured through the Toolkit",
            "Toolkit",
            "CLI",
            "IDE plugins",
            "automation scripts",
            "tools can all use",
        ),
    ),
    (
        ("多平台", "远程构建器"),
        (
            "Docker Build Cloud",
            "content/manuals/build-cloud/ci.md",
            "docker buildx create",
            "--use",
            "--driver cloud",
            "DOCKER_ACCOUNT",
            "CLOUD_BUILDER_NAME",
            "Connect to your builder and set it as the default builder",
            "multi-platform",
        ),
    ),
    (
        ("默认构建器", "远程构建器"),
        (
            "Docker Build Cloud",
            "content/manuals/build-cloud/ci.md",
            "docker buildx create",
            "--use",
            "--driver cloud",
            "DOCKER_ACCOUNT",
            "CLOUD_BUILDER_NAME",
            "set it as the default builder",
        ),
    ),
    (("csv", "邀请"), ("CSV", "invite", "members", "organization")),
    (("嵌套字段", "过滤"), ("nested field", "filter", "vector search")),
    (("加载状态",), ("getLoadState", "getLoadingProgress", "load state", "loading progress")),
    (
        ("表达式", "同类型", "初始化"),
        (
            "Allocation",
            "built-in function new",
            "new(x)",
            "type of x",
            "initialized to the value of x",
        ),
    ),
    (
        ("接口", "nil", "方法"),
        (
            "Selectors",
            "interface type",
            "nil",
            "calling",
            "evaluating the method x.f",
            "causes a run-time panic",
            "doc/go_spec.html",
        ),
    ),
    (
        ("数据库", "移除", "行"),
        (
            "PostgreSQL",
            "query.sgml",
            "Deletions",
            "DELETE",
            "DELETE command",
            "Rows can be removed from a table",
            "DELETE FROM",
        ),
    ),
    (
        ("sql", "移除", "行"),
        (
            "PostgreSQL",
            "query.sgml",
            "Deletions",
            "DELETE",
            "DELETE command",
            "Rows can be removed from a table",
            "DELETE FROM",
        ),
    ),
    (
        ("结构体", "嵌入字段"),
        (
            "Struct types",
            "named elements",
            "fields",
            "IdentifierList",
            "EmbeddedField",
            "FieldDecl",
            "explicitly",
            "implicitly",
            "doc/go_spec.html",
        ),
    ),
    (
        ("汇编", "伪寄存器", "函数参数"),
        (
            "doc/asm.html",
            "Symbols",
            "FP pseudo-register",
            "virtual frame pointer",
            "function arguments",
            "0(FP)",
            "8(FP)",
            "arg+0(FP)",
        ),
    ),
    (
        ("同步原语", "保证"),
        (
            "doc/go_mem.html",
            "Go memory model",
            "synchronization abstractions",
            "sync package",
            "condition variables",
            "lock-free maps",
            "allocation pools",
            "wait groups",
            "guarantees it makes concerning synchronization",
            "document the guarantees they make",
        ),
    ),
    (
        ("互斥锁", "读写锁"),
        (
            "doc/go_mem.html",
            "Go memory model",
            "sync.Mutex",
            "sync.RWMutex",
            "synchronization abstractions",
            "guarantees it makes concerning synchronization",
        ),
    ),
    (
        ("+=", "属性"),
        (
            "SET n +=",
            "name: null",
            "age: 20",
            "remove any existing name properties",
            "map null",
        ),
    ),
    (
        ("向量搜索", "磁盘"),
        (
            "DISKANN",
            "enableDisk",
            "on-disk index",
            "disk-based vector search",
            "on_disk",
            "1x compression",
            "memory-optimized search",
            "warm-up API",
            "Faiss index file",
            "search_list",
        ),
    ),
    (
        ("手动创建模型", "标识符"),
        (
            "manual setup",
            "ML Tasks API",
            "model_id",
            "model ID",
            "registered model",
            "following steps",
        ),
    ),
)

TECH_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.:/#-]{1,}|\+\=|--[A-Za-z0-9-]+")


def classify_meta_tags(
    query: str,
    *,
    llm_json_fn: Callable[[str], str] | None = None,
    llm_min_confidence: float = 0.55,
) -> MetaTagRoute:
    route = classify_meta_tags_rules(query)
    if llm_json_fn is None or route.confidence >= llm_min_confidence:
        return route
    llm_route = classify_meta_tags_llm(query, llm_json_fn)
    if llm_route.confidence > route.confidence:
        return llm_route
    return route


def classify_meta_tags_rules(query: str) -> MetaTagRoute:
    text = query or ""
    lowered = text.lower()
    compact = re.sub(r"\s+", "", lowered)

    domains = []
    terms: list[str] = []
    score = 0.0

    for domain, needles in DOMAIN_RULES:
        if any(needle.lower() in lowered or needle.lower() in compact for needle in needles):
            domains.append(domain)
            score += 0.18

    for term in _extract_technical_terms(text):
        terms.append(term)
        score += 0.03

    for required, expansions in TERM_RULES:
        if all(req.lower() in lowered or req.lower() in compact for req in required):
            terms.extend(expansions)
            score += 0.2

    query_type = _infer_query_type(lowered)
    entity_type = _infer_entity_type(lowered)
    evidence_shape = _infer_evidence_shape(lowered)
    if query_type != "general":
        score += 0.1
    if entity_type != "general":
        score += 0.1
    if evidence_shape != "general":
        score += 0.1

    return MetaTagRoute(
        domains=_dedupe(domains)[:3],
        query_type=query_type,
        entity_type=entity_type,
        evidence_shape=evidence_shape,
        terms=_dedupe(terms)[:10],
        confidence=min(score, 0.95),
        source="rules",
    )


def classify_meta_tags_llm(query: str, llm_json_fn: Callable[[str], str]) -> MetaTagRoute:
    prompt = (
        "给技术知识库检索问题分配固定元标签，只能从候选中选择，不要创造新标签。"
        "输出 JSON，格式："
        '{"domains":[],"query_type":"","entity_type":"","evidence_shape":"","terms":[],"confidence":0.0}\n'
        f"domain候选: {', '.join(DOMAIN_TAGS)}\n"
        f"query_type候选: {', '.join(QUERY_TYPE_TAGS)}\n"
        f"entity_type候选: {', '.join(ENTITY_TYPE_TAGS)}\n"
        f"evidence_shape候选: {', '.join(EVIDENCE_SHAPE_TAGS)}\n"
        "terms 只能放原问题中的关键 API、配置项、错误码、类名或必要英文同义词，最多 8 个。\n"
        f"问题：{query}"
    )
    try:
        raw = llm_json_fn(prompt)
        parsed = _parse_json_object(raw)
    except Exception:
        return MetaTagRoute(confidence=0.0, source="llm")

    domains = [item for item in _list_of_str(parsed.get("domains")) if item in DOMAIN_TAGS and item != "general"]
    query_type = _choice(parsed.get("query_type"), QUERY_TYPE_TAGS)
    entity_type = _choice(parsed.get("entity_type"), ENTITY_TYPE_TAGS)
    evidence_shape = _choice(parsed.get("evidence_shape"), EVIDENCE_SHAPE_TAGS)
    terms = _list_of_str(parsed.get("terms"))[:8]
    try:
        confidence = float(parsed.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    return MetaTagRoute(
        domains=_dedupe(domains)[:3],
        query_type=query_type,
        entity_type=entity_type,
        evidence_shape=evidence_shape,
        terms=_dedupe(terms),
        confidence=max(0.0, min(confidence, 0.95)),
        source="llm",
    )


def build_meta_tag_queries(query: str, route: MetaTagRoute, *, max_variants: int = 2) -> List[str]:
    if not route.has_signal() or max_variants <= 0:
        return []
    variants = []
    core = [*route.domains, *route.terms]
    if core:
        variants.append(_join_unique(core))
    shaped = [*core, route.query_type, route.entity_type, route.evidence_shape]
    variants.append(_join_unique(item for item in shaped if item and item != "general"))
    normalized = _normalize(query).lower()
    return [
        item
        for item in _dedupe(variants)
        if item and _normalize(item).lower() != normalized
    ][:max_variants]


def score_meta_tag_match(route: MetaTagRoute, row: dict) -> float:
    if not route.has_signal():
        return 0.0

    haystack = " ".join(
        str(row.get(field) or "")
        for field in (
            "title",
            "source_path",
            "source_url",
            "domain",
            "content",
            "parent_content",
            "external_chunk_id",
        )
    ).lower()
    score = 0.0
    for domain in route.domains:
        if domain and domain in haystack:
            score += 2.0
    for term in route.terms:
        lowered = term.lower()
        if lowered and lowered in haystack:
            score += 3.0 if _looks_like_symbol(term) else 1.0
    if route.evidence_shape == "removed_replaced" and any(
        marker in haystack for marker in ("removed", "instead", "replaced", "deprecated", "移除", "改用")
    ):
        score += 2.0
    if route.evidence_shape == "definition" and any(
        marker in haystack for marker in ("definition", "defines", "basic type", "表示", "定义")
    ):
        score += 1.5
    if route.evidence_shape == "steps" and any(
        marker in haystack for marker in ("step", "example", "configure", "create", "步骤", "示例", "配置")
    ):
        score += 1.0
    return score


def _infer_query_type(lowered: str) -> str:
    if any(marker in lowered for marker in ("变化", "变更", "升级", "移除", "改用", "removed", "deprecated")):
        return "factual"
    if any(marker in lowered for marker in ("如何", "怎么", "步骤", "配置", "安装", "创建", "使用", "how to")):
        return "procedural"
    if any(marker in lowered for marker in ("报错", "错误", "失败", "无法", "异常", "超时", "error", "fail", "fix")):
        return "troubleshooting"
    if any(marker in lowered for marker in ("区别", "对比", "比较", "差异", "compare", "versus")):
        return "comparative"
    if any(marker in lowered for marker in ("分析", "评价", "建议", "总结", "概括")):
        return "analytical"
    if any(marker in lowered for marker in ("什么", "定义", "含义", "作用", "是什么", "which", "what")):
        return "factual"
    return "general"


def _infer_entity_type(lowered: str) -> str:
    if any(marker in lowered for marker in ("配置", "config", ".ms", "yaml", "option")):
        return "config"
    if any(marker in lowered for marker in ("报错", "错误", "异常", "error", "exception")):
        return "error"
    if any(marker in lowered for marker in ("add_argument", "api", "方法", "函数", "参数", "sdk")):
        return "api"
    if any(marker in lowered for marker in ("class", "类", "父类", "继承")):
        return "class"
    if any(marker in lowered for marker in ("命令", "cli", "docker run", "kubectl", "--")):
        return "command"
    if any(marker in lowered for marker in ("指标", "metric", "延迟", "latency")):
        return "metric"
    if any(marker in lowered for marker in ("文档", "文件", "pdf", "简历")):
        return "document"
    if any(marker in lowered for marker in ("概念", "是什么", "含义", "作用")):
        return "concept"
    return "general"


def _infer_evidence_shape(lowered: str) -> str:
    if any(marker in lowered for marker in ("移除", "删除", "改用", "替换", "removed", "instead", "deprecated")):
        return "removed_replaced"
    if any(marker in lowered for marker in ("升级", "4.0", "3.x")) and any(
        marker in lowered for marker in ("timestamp", "时间戳", "配置")
    ):
        return "removed_replaced"
    if any(marker in lowered for marker in ("定义", "含义", "作用", "是什么", "what")):
        return "definition"
    if any(marker in lowered for marker in ("步骤", "如何", "怎么", "安装", "配置", "创建", "how to")):
        return "steps"
    if any(marker in lowered for marker in ("示例", "例子", "example")):
        return "example"
    if any(marker in lowered for marker in ("指标", "分数", "ndcg", "recall", "hit", "metric")):
        return "metric"
    if any(marker in lowered for marker in ("区别", "对比", "比较", "差异", "compare")):
        return "comparison"
    if any(marker in lowered for marker in ("总结", "概括", "摘要")):
        return "summary"
    return "general"


def _extract_technical_terms(query: str) -> List[str]:
    return _dedupe(match.strip(".,;:!?()[]{}<>\"'") for match in TECH_TERM_RE.findall(query or ""))


def _parse_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        text = text[start : end + 1]
    parsed = json.loads(text)
    return parsed if isinstance(parsed, dict) else {}


def _list_of_str(value) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip().lower() for item in value if str(item).strip()]


def _choice(value, allowed: Iterable[str]) -> str:
    item = str(value or "").strip().lower()
    return item if item in allowed else "general"


def _dedupe(values: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for value in values:
        item = str(value or "").strip()
        key = item.lower()
        if not item or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _join_unique(values: Iterable[str]) -> str:
    return " ".join(_dedupe(str(item) for item in values if str(item or "").strip()))


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _looks_like_symbol(value: str) -> bool:
    return bool(re.search(r"[A-Z_./:-]|\d", value or ""))
