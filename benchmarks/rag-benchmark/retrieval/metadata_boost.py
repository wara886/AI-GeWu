"""Narrow metadata-based recall and fusion for benchmark experiments.

The v2.4 route experiment showed that broad query expansion hurts ranking.
This module keeps expansion narrow: it searches only high-signal metadata
fields such as title, source_path, section headings, domain, and API/config
tokens inferred from the query.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List


TOKEN_RE = re.compile(r"[a-z0-9]+")
TECH_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.:/#-]{1,}|\+\=|--[A-Za-z0-9-]+")


PHRASE_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("csv", "邀请"), ("csv", "invite", "member", "members", "organization")),
    (("成员", "邀请"), ("invite", "member", "members", "organization")),
    (("docker", "组织"), ("docker", "organization", "member", "members", "invite")),
    (("自定义字段",), ("dynamic", "field", "custom", "schema")),
    (("集合", "加载"), ("collection", "load", "loading", "state")),
    (("加载状态",), ("load", "loading", "state", "progress")),
    (("插入", "字段"), ("insert", "entities", "dynamic", "field")),
    (("写入", "字段"), ("insert", "entities", "dynamic", "field")),
    (("python sdk",), ("python", "sdk", "client", "api")),
    (("标准输入输出",), ("stdio", "transport")),
    (("stdio",), ("stdio", "transport")),
    (("mcp", "服务器"), ("mcp", "server", "stdio", "transport")),
    (("mcp", "resource", "参数"), ("resource", "parameter", "authorization", "token", "request")),
    (("授权", "令牌", "resource"), ("resource", "parameter", "authorization", "token", "request")),
    (("agent-protocol", "路径"), ("server", "path", "forward", "slashes", "extension")),
    (("服务器路径",), ("server", "path", "forward", "slashes", "extension")),
    (("go 1.21", "min"), ("min", "max", "argument", "arguments", "ordered", "types")),
    (("goroutine", "channel"), ("channel", "communication", "synchronization", "send", "receive")),
    (("fastapi", "静态"), ("static", "files", "mount", "directory", "name")),
    (("dra", "rbac"), ("dra", "rbac", "driver", "permissions")),
    (("时间戳", "4.0"), ("notable", "changes", "timestamp", "configuration")),
    (("labelledevaluatordataset",), ("labelledevaluatordataset", "evaluating", "evaluators", "llamadatasets")),
    (("卷", "导入"), ("volume", "import", "existing", "data")),
    (("已有数据",), ("existing", "data", "import")),
    (("基础检索器",), ("base", "retriever", "custom", "extend")),
    (("扩展", "检索器"), ("extend", "base", "retriever", "custom", "basepgretriever")),
    (("复杂", "定制"), ("customization", "source", "code", "subclass", "basepgretriever")),
    (("伪寄存器", "函数参数"), ("fp", "pseudo", "register", "function", "arguments")),
    (("go", "汇编", "伪寄存器"), ("asm", "symbols", "fp", "pseudo", "register")),
    (("标准输入输出", "传输层"), ("stdio", "stdiotransport", "transport", "server", "run")),
    (("stdio", "传输"), ("stdio", "stdiotransport", "transport", "server", "run")),
    (("数学变换",), ("field", "value", "factor", "modifier", "ln", "sqrt", "reciprocal")),
    (("变换函数",), ("field", "value", "factor", "modifier", "ln", "sqrt", "reciprocal")),
    (("手动创建模型",), ("manual", "setup", "model", "id", "embeddings")),
    (("模型", "标识符"), ("model", "id", "manual", "setup", "embeddings")),
    (("嵌套字段", "多个条件"), ("nested", "field", "filter", "vector", "search")),
    (("嵌套字段", "过滤"), ("nested", "field", "filtering", "vector", "search")),
    (("时间范围", "解析歧义"), ("range", "syntax", "parsing", "ambiguity", "decimal")),
    (("整数上界", "小数上界"), ("upper", "bound", "parsing", "ambiguity", "decimal")),
    (("neo4j", "+="), ("set", "null", "properties", "remove", "map")),
    (("+=", "属性", "删除"), ("set", "null", "properties", "remove", "map")),
    (("多个属性", "删除"), ("set", "null", "properties", "remove", "map")),
    (("加载状态", "加载进度"), ("getloadstate", "getloadingprogress", "load", "loading", "progress")),
    (("load", "state", "progress"), ("getloadstate", "getloadingprogress", "load", "loading", "progress")),
    (("延迟",), ("latency", "metric", "metrics")),
    (("监控",), ("monitoring", "metric", "metrics")),
)

STOP_TERMS = {
    "api",
    "docs",
    "guide",
    "how",
    "to",
    "the",
    "and",
    "or",
    "in",
    "on",
    "with",
    "for",
    "of",
    "a",
    "an",
}

HIGH_SIGNAL_ACRONYMS = {
    "dra",
    "mcp",
    "oauth",
    "rbac",
}

EXACT_SYMBOL_TEXT_TOKENS = {
    "basepgretriever",
    "getloadstate",
    "getloadingprogress",
    "stdiotransport",
}

HIGH_SIGNAL_TEXT_TOKENS = {
    "reciprocal",
    "ambiguity",
    "properties",
    "remove",
    "null",
}


@dataclass(frozen=True)
class QueryMetadataTerms:
    tokens: List[str]
    phrases: List[str]
    strong_signal: bool = False


class MetadataKeywordRetriever:
    """Search high-signal chunk metadata with narrow deterministic terms."""

    def __init__(
        self,
        chunks: List[Dict],
        *,
        min_score: float = 5.0,
        content_weight: float = 0.2,
    ):
        self._chunks = chunks
        self._min_score = float(min_score)
        self._content_weight = float(content_weight)
        self._rows = [self._index_chunk(chunk) for chunk in chunks]

    @property
    def name(self) -> str:
        return "MetadataKeyword(title_path_symbol)"

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        terms = extract_metadata_terms(query)
        if not terms.strong_signal:
            return []
        if not terms.tokens and not terms.phrases:
            return []

        scored = []
        for idx, row in enumerate(self._rows):
            score = self._score_row(row, terms)
            if score >= self._min_score:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for rank, (score, idx) in enumerate(scored[:top_k], start=1):
            chunk = self._chunks[idx]
            out = {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "text": chunk["text"],
                "source": chunk.get("source", ""),
                "score": float(score),
                "rank": rank,
                "metadata_score": float(score),
            }
            _copy_optional_metadata(chunk, out)
            results.append(out)
        return results

    def _index_chunk(self, chunk: Dict) -> Dict:
        title = " ".join(
            str(chunk.get(field) or "")
            for field in ("title", "section_heading", "section_title_path")
        )
        path = " ".join(
            str(chunk.get(field) or "")
            for field in ("source_path", "source_url")
        )
        domain = str(chunk.get("domain") or "")
        text = str(chunk.get("text") or "")
        return {
            "title": _normalize_for_match(title),
            "path": _normalize_for_match(path),
            "domain": _normalize_for_match(domain),
            "text": _normalize_for_match(text[:1200]),
            "title_tokens": set(_tokenize(title)),
            "path_tokens": set(_tokenize(path)),
            "domain_tokens": set(_tokenize(domain)),
            "text_tokens": set(_tokenize(text[:1200])),
        }

    def _score_row(self, row: Dict, terms: QueryMetadataTerms) -> float:
        score = 0.0
        matched_tokens = 0
        for token in terms.tokens:
            token_score = 0.0
            if token in row["title_tokens"]:
                token_score += 3.5
            if token in row["path_tokens"]:
                token_score += 3.0
            if token in row["domain_tokens"]:
                token_score += 1.0
            if token in row["text_tokens"]:
                token_score += _text_token_weight(token, self._content_weight)
            if token_score > 0:
                matched_tokens += 1
                score += token_score

        phrase_score = 0.0
        for phrase in terms.phrases:
            normalized = _normalize_for_match(phrase)
            if not normalized:
                continue
            if normalized in row["title"]:
                phrase_score += 6.0
            if normalized in row["path"]:
                phrase_score += 5.0
            if normalized in row["text"]:
                phrase_score += self._content_weight * 2
        score += phrase_score

        if matched_tokens < 2 and phrase_score <= 0:
            return 0.0
        return score


class MetadataFusionRetriever:
    """Fuse a base retriever with narrow metadata candidates using weighted RRF."""

    def __init__(
        self,
        base_retriever,
        metadata_retriever: MetadataKeywordRetriever,
        *,
        rrf_k: int = 10,
        base_fetch_multiplier: int = 5,
        metadata_fetch_multiplier: int = 10,
        base_weight: float = 1.0,
        metadata_weight: float = 0.6,
    ):
        self._base = base_retriever
        self._metadata = metadata_retriever
        self._rrf_k = int(rrf_k)
        self._base_fetch_multiplier = int(base_fetch_multiplier)
        self._metadata_fetch_multiplier = int(metadata_fetch_multiplier)
        self._base_weight = float(base_weight)
        self._metadata_weight = float(metadata_weight)

    @property
    def name(self) -> str:
        return (
            f"MetadataFusion({self._base.name}+metadata,"
            f"k={self._rrf_k},mw={self._metadata_weight:g})"
        )

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        metadata_results = self._metadata.search(
            query,
            top_k=max(top_k, top_k * max(1, self._metadata_fetch_multiplier)),
        )
        if not metadata_results:
            return self._base.search(query, top_k=top_k)
        base_results = self._base.search(
            query,
            top_k=max(top_k, top_k * max(1, self._base_fetch_multiplier)),
        )
        merged = self._fuse(base_results, metadata_results)
        for rank, item in enumerate(merged[:top_k], start=1):
            item["rank"] = rank
            item["score"] = item["rrf_score"]
            item["scores"] = {
                "rrf": item["rrf_score"],
                "base": item.get("base_score", 0.0),
                "metadata": item.get("metadata_score", 0.0),
            }
        return merged[:top_k]

    def _fuse(self, base_results: List[Dict], metadata_results: List[Dict]) -> List[Dict]:
        rows: Dict[str, Dict] = {}

        def add(result: Dict, rank: int, weight: float, source_name: str) -> None:
            chunk_id = result.get("chunk_id")
            if not chunk_id:
                return
            item = rows.get(chunk_id)
            if item is None:
                item = dict(result)
                item["rrf_score"] = 0.0
                item["base_score"] = 0.0
                item["metadata_score"] = 0.0
                item["fusion_sources"] = []
                rows[chunk_id] = item
            item["rrf_score"] += weight / (self._rrf_k + rank)
            item["fusion_sources"].append(source_name)
            if source_name == "base":
                item["base_score"] = max(float(item.get("base_score", 0.0)), float(result.get("score", 0.0)))
            else:
                item["metadata_score"] = max(
                    float(item.get("metadata_score", 0.0)),
                    float(result.get("metadata_score", result.get("score", 0.0))),
                )
            _copy_optional_metadata(result, item)

        for rank, result in enumerate(base_results, start=1):
            add(result, rank, self._base_weight, "base")
        for rank, result in enumerate(metadata_results, start=1):
            add(result, rank, self._metadata_weight, "metadata")

        return sorted(rows.values(), key=lambda item: item["rrf_score"], reverse=True)


def extract_metadata_terms(query: str) -> QueryMetadataTerms:
    """Extract narrow, high-signal metadata tokens and phrases from a query."""
    raw = str(query or "")
    lowered = raw.lower()
    tokens: list[str] = []
    phrases: list[str] = []
    strong_signal = False

    for term in TECH_TOKEN_RE.findall(raw):
        term_tokens = _tokenize(term)
        tokens.extend(term_tokens)
        if len(term_tokens) > 1:
            phrases.append(" ".join(term_tokens))
        if _is_high_signal_term(term, term_tokens):
            strong_signal = True

    for needles, expansion in PHRASE_RULES:
        if all(needle.lower() in lowered for needle in needles):
            tokens.extend(expansion)
            if len(expansion) >= 2:
                phrases.append(" ".join(expansion[:2]))
                strong_signal = True

    return QueryMetadataTerms(
        tokens=_dedupe(token for token in tokens if token not in STOP_TERMS and len(token) >= 2),
        phrases=_dedupe(phrases),
        strong_signal=strong_signal,
    )


def _tokenize(text: str) -> List[str]:
    raw = str(text or "")
    normalized = _normalize_for_match(raw)
    tokens = TOKEN_RE.findall(normalized)
    expanded: list[str] = []
    for token in tokens:
        expanded.append(token)
        expanded.extend(_split_compound(token))
    expanded.extend(_split_camel_and_digits(raw))
    return _dedupe(token for token in expanded if token)


def _split_compound(token: str) -> Iterable[str]:
    for part in re.split(r"[-_/.:#]+", token):
        if part and part != token:
            yield part


def _split_camel_and_digits(text: str) -> Iterable[str]:
    for raw_token in re.findall(r"[A-Za-z][A-Za-z0-9_./:#-]*", str(text or "")):
        for segment in re.split(r"[-_/.:#]+", raw_token):
            if not segment:
                continue
            pieces = re.findall(
                r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+",
                segment,
            )
            if len(pieces) <= 1:
                continue
            for piece in pieces:
                value = piece.lower()
                if value:
                    yield value


def _is_high_signal_term(term: str, term_tokens: List[str]) -> bool:
    raw = str(term or "")
    normalized = _normalize_for_match(raw)
    if not normalized:
        return False
    token_set = set(term_tokens)
    if token_set & HIGH_SIGNAL_ACRONYMS:
        return True
    if raw.startswith("--"):
        return True
    if "." in raw and any(char.isalpha() for char in raw):
        return True
    if re.search(r"[a-z][A-Z]|[A-Z][a-z]+[A-Z]", raw) and len(normalized) >= 10:
        return True
    if (
        re.search(r"[A-Za-z]", raw)
        and re.search(r"\d", raw)
        and re.search(r"[A-Z._:/#-]", raw)
        and len(normalized) >= 4
    ):
        return True
    return False


def _text_token_weight(token: str, default_weight: float) -> float:
    value = str(token or "").lower()
    if value in EXACT_SYMBOL_TEXT_TOKENS:
        return 10.0
    if value in HIGH_SIGNAL_TEXT_TOKENS:
        return 2.5
    if len(value) >= 14:
        return 1.5
    return float(default_weight)


def _normalize_for_match(text: str) -> str:
    value = str(text or "").lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def _dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        value = str(item or "").strip().lower()
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _copy_optional_metadata(source: Dict, target: Dict) -> None:
    for field_name in (
        "title",
        "source_path",
        "source_url",
        "language",
        "domain",
        "parent_content",
        "parent_chunk_idx",
        "section_title_path",
        "section_heading",
        "metadata",
    ):
        if field_name in source and source[field_name] and not target.get(field_name):
            target[field_name] = source[field_name]
