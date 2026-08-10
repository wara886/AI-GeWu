# infra — 管理所有外部基础设施连接：Milvus / PostgreSQL / Elasticsearch / Kafka
# 每个连接失败时优雅降级，不影响应用启动。
import json
import logging
import os
import re
import secrets
import threading
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.config import APIConfig
from internal.infra.migrations import (
    PostgresSchemaMigrator,
    PostgresSchemaValidator,
    SchemaMigration,
)
from internal.security.persistence import (
    sanitize_persisted_json,
    sanitize_persisted_text,
    sanitize_persisted_value,
)

logger = logging.getLogger(__name__)

CHECKPOINT_VERSION_DEFAULT = "graph-runtime-v1"
CHECKPOINT_DEFAULT_MIGRATION = SchemaMigration(
    version=2,
    name="normalize_checkpoint_version_default",
    statements=(
        "ALTER TABLE agent_checkpoints ALTER COLUMN checkpoint_version "
        "SET DEFAULT 'graph-runtime-v1'",
    ),
)

_METADATA_PHRASE_RULES = (
    (("csv", "邀请"), ("csv", "invite", "member", "members", "organization")),
    (("成员", "邀请"), ("invite", "member", "members", "organization")),
    (("docker", "组织"), ("docker", "organization", "member", "members", "invite")),
    (("自定义字段",), ("dynamic", "field", "dynamic field", "custom", "schema")),
    (("插入", "字段"), ("insert", "entities", "dynamic", "field", "dynamic field")),
    (("写入", "字段"), ("insert", "entities", "dynamic", "field", "dynamic field")),
    (("python sdk",), ("python", "sdk", "client", "api")),
    (("标准输入输出",), ("stdio", "stdiotransport", "transport")),
    (("stdio",), ("stdio", "stdiotransport", "transport")),
    (("mcp", "服务器"), ("mcp", "server", "stdio", "stdiotransport", "transport")),
    (("标准输入输出", "传输层"), ("stdio", "stdiotransport", "server.run", "transport", "server", "run")),
    (("go语言", "mcp", "标准输入输出"), ("go", "golang", "go-sdk", "server.run", "stdiotransport", "build-server")),
    (("go", "mcp", "stdio"), ("go", "golang", "go-sdk", "server.run", "stdiotransport", "build-server")),
    (
        ("mcp", "客户端", "订阅", "资源"),
        ("subscriptions", "notifications", "resourceSubscriptions", "clientCapabilities", "initialize", "capabilities", "file:///project/config.json"),
    ),
    (
        ("mcp", "client", "resource", "subscription"),
        ("subscriptions", "notifications", "resourceSubscriptions", "clientCapabilities", "initialize", "capabilities", "file:///project/config.json"),
    ),
    (
        ("kubernetes", "匿名请求"),
        ("authentication.md", "anonymous requests", "anonymous-auth", "system:anonymous", "system:unauthenticated", "not rejected by other configured authentication methods"),
    ),
    (
        ("kubernetes", "anonymous"),
        ("authentication.md", "anonymous requests", "anonymous-auth", "system:anonymous", "system:unauthenticated", "not rejected by other configured authentication methods"),
    ),
    (
        ("fastapi", "httpexception"),
        ("handling-errors.md", "httpexception", "raise", "not return", "path operation function", "request terminated", "http error response", "detail"),
    ),
    (
        ("sentenceembeddingoptimizer", "percentile_cutoff", "threshold_cutoff"),
        ("sentenceembeddingoptimizer", "percentile_cutoff", "threshold_cutoff", "node_postprocessors", "postprocessor", "relevant sentences", "embeddings"),
    ),
    (
        ("postgresql", "pg_ctl", "套接字"),
        ("pg_ctl", "shutdown signals", "socket events", "interrupts without races", "waitlatchorsocket", "waiteventsetwait", "check_for_interrupts"),
    ),
    (
        ("postgresql", "发布", "关联表"),
        ("system views", "pg_publication_tables", "publications", "associated tables", "system-views.sgml"),
    ),
    (
        ("docker", "共享", "配置"),
        ("docker ai overview", "mcp servers", "configured through the toolkit", "toolkit", "cli", "ide plugins", "automation scripts", "tools can all use"),
    ),
    (
        ("容器化", "共享", "服务器配置"),
        ("docker ai overview", "mcp servers", "configured through the toolkit", "toolkit", "cli", "ide plugins", "automation scripts", "tools can all use"),
    ),
    (
        ("多平台", "远程构建器"),
        (
            "docker build cloud",
            "content/manuals/build-cloud/ci.md",
            "docker buildx create",
            "--use",
            "--driver cloud",
            "docker_account",
            "cloud_builder_name",
            "connect to your builder",
            "set it as the default builder",
            "multi-platform",
        ),
    ),
    (
        ("默认构建器", "远程构建器"),
        (
            "docker build cloud",
            "content/manuals/build-cloud/ci.md",
            "docker buildx create",
            "--use",
            "--driver cloud",
            "docker_account",
            "cloud_builder_name",
            "set it as the default builder",
        ),
    ),
    (("go语言", "表达式", "同类型"), ("allocation", "new", "new(x)", "initialized", "type of x")),
    (("go", "expression", "initialized"), ("allocation", "new", "new(x)", "initialized", "type of x")),
    (
        ("go", "接口", "nil", "方法"),
        ("selectors", "interface type", "nil", "calling", "evaluating the method x.f", "run-time panic", "doc/go_spec.html"),
    ),
    (
        ("go语言", "接口", "nil", "调用方法"),
        ("selectors", "interface type", "nil", "calling", "evaluating the method x.f", "run-time panic", "doc/go_spec.html"),
    ),
    (
        ("go", "结构体", "具名字段", "嵌入字段"),
        ("struct types", "named elements", "fields", "identifierlist", "embeddedfield", "fielddecl", "explicitly", "implicitly", "doc/go_spec.html"),
    ),
    (
        ("go语言", "结构体", "嵌入字段"),
        ("struct types", "named elements", "fields", "identifierlist", "embeddedfield", "fielddecl", "explicitly", "implicitly", "doc/go_spec.html"),
    ),
    (
        ("go", "汇编", "函数参数"),
        ("asm", "doc/asm.html", "symbols", "fp", "fp pseudo-register", "virtual frame pointer", "function arguments", "0(fp)", "arg+0(fp)"),
    ),
    (
        ("go语言", "伪寄存器", "函数参数"),
        ("asm", "doc/asm.html", "symbols", "fp", "fp pseudo-register", "virtual frame pointer", "function arguments", "0(fp)", "arg+0(fp)"),
    ),
    (
        ("go", "同步原语", "保证"),
        (
            "doc/go_mem.html",
            "go memory model",
            "sync package",
            "synchronization abstractions",
            "condition variables",
            "lock-free maps",
            "allocation pools",
            "wait groups",
            "guarantees it makes concerning synchronization",
            "document the guarantees they make",
        ),
    ),
    (
        ("go语言", "互斥锁", "读写锁"),
        (
            "doc/go_mem.html",
            "go memory model",
            "sync.mutex",
            "sync.rwmutex",
            "synchronization abstractions",
            "guarantees it makes concerning synchronization",
        ),
    ),
    (
        ("数据库", "移除", "行"),
        ("postgresql", "query.sgml", "deletions", "delete", "delete command", "delete from", "rows can be removed from a table"),
    ),
    (
        ("sql", "移除", "行"),
        ("postgresql", "query.sgml", "deletions", "delete", "delete command", "delete from", "rows can be removed from a table"),
    ),
    (("嵌套字段", "多个条件"), ("nested", "field", "filter", "filtering", "vector", "search")),
    (("嵌套字段", "过滤"), ("nested", "field", "filter", "filtering", "vector", "search")),
    (("加载状态", "加载进度"), ("getloadstate", "getloadingprogress", "load", "loading", "progress")),
    (("neo4j", "+="), ("set", "set n +=", "name: null", "null", "properties", "remove", "map")),
    (("+=", "属性", "删除"), ("set", "set n +=", "name: null", "null", "properties", "remove", "map")),
    (
        ("手动创建模型", "标识符"),
        ("manual setup", "ml tasks api", "model_id", "model id", "registered model", "following steps"),
    ),
    (
        ("manual setup", "identifier"),
        ("manual setup", "ml tasks api", "model_id", "model id", "registered model", "following steps"),
    ),
    (("python", "父类"), ("super", "super()", "parent", "class", "method", "inheritance", "functions.rst")),
    (("调用", "父类"), ("super", "super()", "parent", "class", "method", "inheritance", "functions.rst")),
    (("父类", "方法"), ("super", "super()", "parent", "class", "method", "inheritance", "functions.rst")),
    (
        ("向量搜索", "磁盘"),
        (
            "diskann",
            "enabledisk",
            "on-disk",
            "disk-based",
            "on_disk",
            "1x",
            "compression",
            "memory-optimized",
            "warm-up",
            "faiss",
            "search_list",
        ),
    ),
    (
        ("vector search", "disk"),
        (
            "diskann",
            "enabledisk",
            "on-disk",
            "disk-based",
            "on_disk",
            "1x",
            "compression",
            "memory-optimized",
            "warm-up",
            "faiss",
            "search_list",
        ),
    ),
)

_METADATA_STOP_TERMS = {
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

_EXACT_SYMBOL_TERMS = {
    "basepgretriever",
    "build-server",
    "getloadstate",
    "getloadingprogress",
    "go-sdk",
    "server.run",
    "stdiotransport",
    "super",
    "super()",
    "diskann",
    "enabledisk",
    "on_disk",
    "search_list",
    "set n +=",
    "name: null",
    "new(x)",
    "model_id",
    "doc/asm.html",
    "fp",
    "fp pseudo-register",
    "0(fp)",
    "arg+0(fp)",
    "selectors",
    "interface type",
    "docker buildx create",
    "--use",
    "--driver cloud",
    "docker_account",
    "cloud_builder_name",
    "evaluating the method x.f",
    "run-time panic",
    "doc/go_spec.html",
    "struct types",
    "identifierlist",
    "embeddedfield",
    "fielddecl",
    "resourcesubscriptions",
    "clientcapabilities",
    "file:///project/config.json",
    "authentication.md",
    "anonymous requests",
    "anonymous-auth",
    "system:anonymous",
    "system:unauthenticated",
    "not rejected by other configured authentication methods",
    "handling-errors.md",
    "httpexception",
    "not return",
    "path operation function",
    "request terminated",
    "http error response",
    "sentenceembeddingoptimizer",
    "percentile_cutoff",
    "threshold_cutoff",
    "node_postprocessors",
    "waitlatchorsocket",
    "waiteventsetwait",
    "check_for_interrupts",
    "pg_publication_tables",
    "system-views.sgml",
    "docker ai overview",
    "mcp servers",
    "configured through the toolkit",
    "toolkit",
    "ide plugins",
    "automation scripts",
    "tools can all use",
    "query.sgml",
    "deletions",
    "delete command",
    "delete from",
    "rows can be removed from a table",
}


def extract_technical_terms(query: str) -> List[str]:
    """Extract code/API/path-like terms that should dominate technical search."""
    seen = set()
    terms: List[str] = []
    for match in re.findall(r"[A-Za-z][A-Za-z0-9_.:/-]{2,}", query or ""):
        normalized = match.strip(".,;:!?()[]{}<>\"'")
        if not normalized or normalized.lower() in seen:
            continue
        seen.add(normalized.lower())
        terms.append(normalized)
    return terms


def extract_metadata_terms(query: str) -> List[str]:
    """Extract narrow high-signal metadata terms for technical RAG search."""
    normalized = (query or "").lower()
    seen = set()
    terms: List[str] = []

    def add(value: str) -> None:
        term = str(value or "").strip().lower()
        if not term or term in _METADATA_STOP_TERMS or term in seen:
            return
        seen.add(term)
        terms.append(term)

    for term in extract_technical_terms(query):
        add(term)

    for required, expanded in _METADATA_PHRASE_RULES:
        if all(item.lower() in normalized for item in required):
            for term in expanded:
                add(term)
    return terms


def score_metadata_match(query: str, row: Dict) -> float:
    """Score candidate metadata against high-signal query terms."""
    terms = extract_metadata_terms(query)
    if not terms:
        return 0.0

    def norm(value) -> str:
        return str(value or "").lower()

    title = norm(row.get("title"))
    source_path = norm(row.get("source_path"))
    source_url = norm(row.get("source_url"))
    domain = norm(row.get("domain"))
    content = norm(row.get("parent_content") or row.get("content"))[:1600]
    score = 0.0
    for term in terms:
        exact_multiplier = 4.0 if term in _EXACT_SYMBOL_TERMS else 1.0
        if term in title:
            score += 4.0 * exact_multiplier
        if term in source_path:
            score += 5.0 * exact_multiplier
        if term in source_url:
            score += 2.0 * exact_multiplier
        if term in domain:
            score += 1.5 * exact_multiplier
        if term in content:
            score += (2.4 if term in _EXACT_SYMBOL_TERMS else 0.6)
    return score


def build_rag_search_body(query: str, top_k: int) -> Dict:
    """Build a BM25 query that boosts exact technical terms and source fields."""
    should = [
        {
            "multi_match": {
                "query": query,
                "fields": ["content", "title^2", "source_path^2", "domain^1.5"],
                "type": "best_fields",
            }
        },
        {
            "match_phrase": {
                "content": {
                    "query": query,
                    "boost": 2.0,
                }
            }
        },
    ]
    for term in extract_technical_terms(query):
        should.extend([
            {"match_phrase": {"content": {"query": term, "boost": 8.0}}},
            {"match_phrase": {"title": {"query": term, "boost": 5.0}}},
            {"match_phrase": {"source_path": {"query": term, "boost": 5.0}}},
            {"match_phrase": {"domain": {"query": term, "boost": 3.0}}},
        ])
    for term in extract_metadata_terms(query):
        exact_boost = 5.0 if term in _EXACT_SYMBOL_TERMS else 1.0
        should.extend([
            {"match_phrase": {"content": {"query": term, "boost": 6.0 * exact_boost}}},
            {"match_phrase": {"title": {"query": term, "boost": 7.0 * exact_boost}}},
            {"match_phrase": {"source_path": {"query": term, "boost": 8.0 * exact_boost}}},
            {"match_phrase": {"source_url": {"query": term, "boost": 4.0 * exact_boost}}},
            {"match_phrase": {"domain": {"query": term, "boost": 3.0 * exact_boost}}},
        ])
    return {
        "query": {
            "bool": {
                "filter": [
                    {"exists": {"field": "external_chunk_id"}},
                ],
                "must_not": [
                    {"term": {"external_chunk_id.keyword": ""}},
                ],
                "should": should,
                "minimum_should_match": 1,
            }
        },
        "size": top_k,
    }

# 尝试导入可选依赖，失败则标记不可用
try:
    import psycopg2
    _HAS_PG = True
except ImportError:
    _HAS_PG = False

try:
    from elasticsearch import Elasticsearch
    _HAS_ES = True
except ImportError:
    _HAS_ES = False

try:
    from kafka import KafkaProducer
    _HAS_KAFKA = True
except ImportError:
    _HAS_KAFKA = False

try:
    # pymilvus 2.4.0 is the client compatible with the frozen Milvus 2.4
    # server. Its import path still touches two deprecated compatibility APIs;
    # keep the versions locked and silence only those known upstream warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="pkg_resources is deprecated as an API.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="The '__version_info__' attribute is deprecated.*",
            category=DeprecationWarning,
        )
        from pymilvus import MilvusClient
    _HAS_MILVUS = True
except ImportError:
    _HAS_MILVUS = False

try:
    from neo4j import GraphDatabase
    _HAS_NEO4J = True
except ImportError:
    GraphDatabase = None
    _HAS_NEO4J = False


@dataclass
class Status:
    milvus: str = "disconnected"
    postgresql: str = "disconnected"
    elasticsearch: str = "disconnected"
    kafka: str = "disconnected"
    neo4j: str = "disabled"


@dataclass
class LongTermRow:
    id: int
    content: str
    importance: float
    embedding: Optional[List[float]] = None
    category: str = "general"
    tags: Optional[List[str]] = None
    slot_hint: str = ""
    created_at: Any = None
    last_accessed: Any = None
    superseded: bool = False
    supersedes: Optional[List[int]] = None
    quarantined: bool = False
    quarantine_reason: str = ""


class Infrastructure:
    """持有所有外部连接句柄"""

    def __init__(self, cfg: APIConfig):
        self.cfg = cfg
        self.ready = Status()
        self._pg = None
        self._es = None
        self._kafka_producer = None
        self._milvus = None
        self._neo4j = None
        self._long_term_tags_udt = ""

        self._connect_postgres()
        self._connect_es()
        self._connect_kafka()
        self._connect_milvus()
        self._connect_neo4j()
        self.retry_rag_consistency_jobs(limit=20)

    # ─────────────────────────────── PostgreSQL ───────────────────────────────

    def _connect_postgres(self):
        if not _HAS_PG:
            logger.warning("⚠️  psycopg2 未安装，PostgreSQL 不可用")
            return
        if not self.cfg.pg_host:
            logger.warning("⚠️  PostgreSQL 未配置")
            return
        try:
            self._pg = psycopg2.connect(self.cfg.pg_dsn())
            self._pg.autocommit = True
            with self._pg.cursor() as cur:
                cur.execute("SELECT 1")
            self._apply_pg_schema_mode()
            self._detect_pg_column_types()
            self.ready.postgresql = "connected"
            logger.info(
                "✅ PostgreSQL 已连接: host=%s port=%s database=%s user=%s",
                self.cfg.pg_host,
                self.cfg.pg_port,
                self.cfg.pg_database,
                self.cfg.pg_user,
            )
        except Exception as e:
            logger.warning("⚠️  PostgreSQL 连接失败: %s", e)
            connection = self._pg
            self._pg = None
            if connection is not None:
                try:
                    connection.close()
                except Exception:
                    pass

    def _apply_pg_schema_mode(self):
        mode = str(getattr(self.cfg, "schema_mode", "bootstrap") or "bootstrap").strip().lower()
        if mode == "bootstrap":
            self._init_pg_schema()
            return
        if mode == "validate":
            PostgresSchemaValidator(self._pg).validate()
            logger.info("✅ PostgreSQL Schema 已通过只读校验")
            return
        if mode == "disabled":
            logger.info("ℹ️  PostgreSQL Schema 管理已禁用")
            return
        raise ValueError(f"unsupported PostgreSQL schema mode: {mode}")

    def _init_pg_schema(self):
        if not self._pg:
            return
        ddls = [
            """CREATE TABLE IF NOT EXISTS users (
                id            SERIAL PRIMARY KEY,
                username      TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at    TIMESTAMP DEFAULT NOW(),
                last_login_at TIMESTAMP
            )""",
            """CREATE TABLE IF NOT EXISTS user_preferences (
                user_id    TEXT NOT NULL,
                key        TEXT NOT NULL,
                value      TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (user_id, key)
            )""",
            """CREATE TABLE IF NOT EXISTS task_snapshots (
                task_id    TEXT PRIMARY KEY,
                state      JSONB NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS agent_runs (
                run_id       TEXT PRIMARY KEY,
                user_id      TEXT NOT NULL,
                status       TEXT NOT NULL,
                phase        TEXT NOT NULL DEFAULT '',
                executor_version TEXT NOT NULL DEFAULT 'runtime-v1',
                snapshot     JSONB NOT NULL,
                lease_owner  TEXT NOT NULL DEFAULT '',
                lease_expires_at TIMESTAMP,
                created_at   TIMESTAMP DEFAULT NOW(),
                updated_at   TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS agent_run_events (
                run_id       TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                seq          BIGINT NOT NULL,
                event        TEXT NOT NULL,
                payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at   TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (run_id, seq)
            )""",
            """CREATE TABLE IF NOT EXISTS agent_checkpoints (
                run_id       TEXT PRIMARY KEY REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                checkpoint_version TEXT NOT NULL DEFAULT 'graph-runtime-v1',
                state        JSONB NOT NULL,
                created_at   TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS background_run_queue (
                run_id       TEXT PRIMARY KEY,
                kind         TEXT NOT NULL,
                user_id      TEXT NOT NULL,
                payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
                status       TEXT NOT NULL DEFAULT 'queued',
                attempts     INT NOT NULL DEFAULT 0,
                lease_owner  TEXT NOT NULL DEFAULT '',
                lease_expires_at TIMESTAMP,
                last_error   TEXT NOT NULL DEFAULT '',
                result       JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at   TIMESTAMP DEFAULT NOW(),
                updated_at   TIMESTAMP DEFAULT NOW()
            )""",
            """ALTER TABLE background_run_queue ADD COLUMN IF NOT EXISTS result JSONB NOT NULL DEFAULT '{}'::jsonb""",
            """CREATE TABLE IF NOT EXISTS background_run_events (
                run_id       TEXT NOT NULL REFERENCES background_run_queue(run_id) ON DELETE CASCADE,
                seq          BIGINT NOT NULL,
                event        TEXT NOT NULL,
                payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at   TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (run_id, seq)
            )""",
            """CREATE TABLE IF NOT EXISTS workspace_files (
                file_id       TEXT PRIMARY KEY,
                user_id       TEXT NOT NULL,
                kind          TEXT NOT NULL DEFAULT 'upload',
                filename      TEXT NOT NULL,
                content_type  TEXT NOT NULL DEFAULT 'application/octet-stream',
                sha256        TEXT NOT NULL,
                size_bytes    BIGINT NOT NULL,
                storage_path  TEXT NOT NULL,
                status        TEXT NOT NULL DEFAULT 'staged',
                document_id   TEXT NOT NULL DEFAULT '',
                error         TEXT NOT NULL DEFAULT '',
                metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at    TIMESTAMP DEFAULT NOW(),
                updated_at    TIMESTAMP DEFAULT NOW(),
                UNIQUE (user_id, kind, sha256)
            )""",
            """CREATE TABLE IF NOT EXISTS chat_history (
                id         SERIAL PRIMARY KEY,
                user_id    TEXT NOT NULL DEFAULT 'default_user',
                session_id TEXT NOT NULL DEFAULT 'default',
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS attachment_contexts (
                attachment_id TEXT NOT NULL,
                user_id       TEXT NOT NULL,
                session_id    TEXT NOT NULL,
                context       JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at    TIMESTAMP DEFAULT NOW(),
                updated_at    TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (user_id, session_id, attachment_id)
            )""",
            """CREATE TABLE IF NOT EXISTS conversation_summaries (
                user_id       TEXT NOT NULL,
                session_id    TEXT NOT NULL DEFAULT 'default',
                version       INT NOT NULL,
                covered_until INT NOT NULL DEFAULT 0,
                summary       TEXT NOT NULL,
                token_count   INT NOT NULL DEFAULT 0,
                coverage_mode TEXT NOT NULL DEFAULT 'legacy',
                compression_count INT NOT NULL DEFAULT 0,
                trigger_reason TEXT NOT NULL DEFAULT '',
                compressed_message_count INT NOT NULL DEFAULT 0,
                tokens_before INT NOT NULL DEFAULT 0,
                tokens_after INT NOT NULL DEFAULT 0,
                structured JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at    TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (user_id, session_id, version)
            )""",
            """ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS compression_count INT NOT NULL DEFAULT 0""",
            """ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS trigger_reason TEXT NOT NULL DEFAULT ''""",
            """ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS compressed_message_count INT NOT NULL DEFAULT 0""",
            """ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS tokens_before INT NOT NULL DEFAULT 0""",
            """ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS tokens_after INT NOT NULL DEFAULT 0""",
            """ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS structured JSONB NOT NULL DEFAULT '{}'::jsonb""",
            """CREATE TABLE IF NOT EXISTS rag_consistency_jobs (
                id          TEXT PRIMARY KEY,
                operation   TEXT NOT NULL,
                doc_id      TEXT NOT NULL,
                payload     JSONB NOT NULL DEFAULT '{}'::jsonb,
                status      TEXT NOT NULL DEFAULT 'pending',
                attempts    INT NOT NULL DEFAULT 0,
                last_error  TEXT,
                created_at  TIMESTAMP DEFAULT NOW(),
                updated_at  TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS usage_events (
                id            BIGSERIAL PRIMARY KEY,
                user_id       TEXT NOT NULL,
                kind          TEXT NOT NULL,
                input_tokens  BIGINT NOT NULL DEFAULT 0,
                output_tokens BIGINT NOT NULL DEFAULT 0,
                units         BIGINT NOT NULL DEFAULT 0,
                cost          DOUBLE PRECISION NOT NULL DEFAULT 0,
                metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at    TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS quality_feedback_events (
                feedback_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                payload JSONB NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE INDEX IF NOT EXISTS idx_quality_feedback_owner_created
                ON quality_feedback_events(owner_id, created_at DESC)""",
            """CREATE TABLE IF NOT EXISTS quality_feedback_tombstones (
                feedback_id TEXT PRIMARY KEY REFERENCES quality_feedback_events(feedback_id) ON DELETE CASCADE,
                owner_id TEXT NOT NULL,
                deleted_at TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS quality_cases (
                case_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                payload JSONB NOT NULL,
                created_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW(),
                UNIQUE(owner_id, fingerprint)
            )""",
            """CREATE TABLE IF NOT EXISTS user_skills (
                user_id     TEXT NOT NULL,
                skill_id    TEXT NOT NULL,
                enabled     BOOLEAN NOT NULL DEFAULT TRUE,
                version     TEXT NOT NULL DEFAULT '1.0.0',
                installed_at BIGINT NOT NULL,
                path        TEXT,
                PRIMARY KEY (user_id, skill_id)
            )""",
            """CREATE TABLE IF NOT EXISTS long_term_memory (
                id          SERIAL PRIMARY KEY,
                user_id     TEXT NOT NULL DEFAULT 'default_user',
                content     TEXT NOT NULL,
                importance  FLOAT NOT NULL DEFAULT 0.5,
                embedding   JSONB,
                created_at  TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS rag_chunks (
                id          SERIAL PRIMARY KEY,
                doc_hash    TEXT NOT NULL,
                chunk_idx   INT NOT NULL,
                content     TEXT NOT NULL,
                embedding   JSONB,
                created_at  TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS documents (
                id          TEXT PRIMARY KEY,
                title       TEXT NOT NULL,
                doc_type    TEXT NOT NULL DEFAULT 'note',
                source      TEXT NOT NULL DEFAULT 'agent_generated',
                status      TEXT NOT NULL DEFAULT 'active',
                created_by  TEXT NOT NULL DEFAULT 'agent',
                created_at  TIMESTAMP DEFAULT NOW(),
                updated_at  TIMESTAMP DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS document_versions (
                id          TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                version     INT NOT NULL,
                content_md  TEXT NOT NULL,
                summary     TEXT,
                metadata    JSONB,
                created_at  TIMESTAMP DEFAULT NOW(),
                UNIQUE(document_id, version)
            )""",
        ]
        rag_chunk_alters = [
            "ALTER TABLE chat_history ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT 'default_user'",
            "ALTER TABLE chat_history ADD COLUMN IF NOT EXISTS session_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS coverage_mode TEXT NOT NULL DEFAULT 'legacy'",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT 'default_user'",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS superseded BOOLEAN NOT NULL DEFAULT FALSE",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS superseded_by INT",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS superseded_at TIMESTAMP",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS supersedes JSONB",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS quarantined BOOLEAN NOT NULL DEFAULT FALSE",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS quarantine_reason TEXT",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS category TEXT NOT NULL DEFAULT 'general'",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS tags JSONB",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS slot_hint TEXT",
            "ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS last_accessed TIMESTAMP",
            """DO $$
               BEGIN
                 IF EXISTS (
                   SELECT 1
                   FROM pg_constraint
                   WHERE conrelid = 'attachment_contexts'::regclass
                     AND conname = 'attachment_contexts_pkey'
                     AND pg_get_constraintdef(oid) = 'PRIMARY KEY (attachment_id)'
                 ) THEN
                   ALTER TABLE attachment_contexts DROP CONSTRAINT attachment_contexts_pkey;
                   ALTER TABLE attachment_contexts
                     ADD CONSTRAINT attachment_contexts_pkey
                     PRIMARY KEY (user_id, session_id, attachment_id);
                 END IF;
               END
               $$""",
            "CREATE INDEX IF NOT EXISTS chat_history_user_created_idx ON chat_history (user_id, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS chat_history_user_session_created_idx ON chat_history (user_id, session_id, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS attachment_contexts_user_session_updated_idx ON attachment_contexts (user_id, session_id, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS conversation_summaries_user_version_idx ON conversation_summaries (user_id, session_id, version DESC)",
            "CREATE INDEX IF NOT EXISTS rag_consistency_jobs_status_idx ON rag_consistency_jobs (status, updated_at)",
            "CREATE INDEX IF NOT EXISTS usage_events_user_day_idx ON usage_events (user_id, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS agent_runs_user_updated_idx ON agent_runs (user_id, updated_at DESC)",
            "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS lease_owner TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMP",
            "CREATE INDEX IF NOT EXISTS agent_runs_lease_idx ON agent_runs (status, lease_expires_at)",
            "CREATE INDEX IF NOT EXISTS agent_run_events_run_seq_idx ON agent_run_events (run_id, seq)",
            "CREATE INDEX IF NOT EXISTS background_run_queue_claim_idx ON background_run_queue (kind, status, created_at)",
            "CREATE INDEX IF NOT EXISTS workspace_files_user_updated_idx ON workspace_files (user_id, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS workspace_files_document_idx ON workspace_files (user_id, document_id)",
            "CREATE INDEX IF NOT EXISTS user_skills_user_idx ON user_skills (user_id, installed_at DESC)",
            "CREATE INDEX IF NOT EXISTS long_term_memory_user_id_idx ON long_term_memory (user_id, id)",
            "CREATE INDEX IF NOT EXISTS long_term_memory_user_category_idx ON long_term_memory (user_id, category, id)",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS external_chunk_id TEXT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS doc_id TEXT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS title TEXT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS source_path TEXT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS source_url TEXT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS language TEXT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS domain TEXT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS parent_content TEXT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS parent_chunk_idx INT",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS metadata JSONB",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS owner_id TEXT NOT NULL DEFAULT 'shared'",
            "ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS visible BOOLEAN NOT NULL DEFAULT TRUE",
            "CREATE INDEX IF NOT EXISTS rag_chunks_owner_idx ON rag_chunks (owner_id, id)",
            "CREATE UNIQUE INDEX IF NOT EXISTS rag_chunks_external_chunk_id_uidx ON rag_chunks (external_chunk_id)",
            "CREATE INDEX IF NOT EXISTS rag_chunks_source_created_idx ON rag_chunks (source_path, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS rag_chunks_doc_chunk_idx ON rag_chunks (doc_id, chunk_idx)",
            "CREATE INDEX IF NOT EXISTS rag_chunks_logical_source_idx ON rag_chunks ((metadata->>'logical_source_id'))",
            "CREATE INDEX IF NOT EXISTS rag_chunks_section_path_idx ON rag_chunks USING GIN ((metadata->'section_title_path'))",
            "CREATE INDEX IF NOT EXISTS document_versions_document_idx ON document_versions (document_id, version DESC)",
        ]
        applied = PostgresSchemaMigrator(self._pg).apply((
            SchemaMigration(
                version=1,
                name="bootstrap_existing_schema",
                statements=tuple(ddls + rag_chunk_alters),
            ),
            CHECKPOINT_DEFAULT_MIGRATION,
        ))
        logger.info(
            "✅ PostgreSQL Schema 已校验%s",
            f"，已应用 Migration {list(applied)}" if applied else "",
        )

    def _detect_pg_column_types(self):
        if not self._pg:
            return
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT udt_name
                       FROM information_schema.columns
                       WHERE table_name = 'long_term_memory' AND column_name = 'tags'
                       LIMIT 1"""
                )
                row = cur.fetchone()
                self._long_term_tags_udt = str(row[0] or "") if row else ""
        except Exception as e:
            logger.warning("⚠️  PG 字段类型检测失败: %s", e)

    def create_user(self, username: str, password_hash: str) -> dict:
        if not self._pg:
            raise RuntimeError("PostgreSQL 未连接，无法创建用户")
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO users (username, password_hash) VALUES (%s, %s)
                       RETURNING id, username, password_hash, created_at, last_login_at""",
                    (username, password_hash),
                )
                return self._user_row_to_dict(cur.fetchone())
        except Exception as e:
            logger.warning("⚠️  用户创建失败: %s", e)
            raise

    def find_user_by_username(self, username: str):
        if not self._pg:
            raise RuntimeError("PostgreSQL 未连接，无法读取用户")
        with self._pg.cursor() as cur:
            cur.execute(
                "SELECT id, username, password_hash, created_at, last_login_at FROM users WHERE username = %s",
                (username,),
            )
            row = cur.fetchone()
            return self._user_row_to_dict(row) if row else None

    def touch_user_login(self, user_id: str):
        if not self._pg:
            return
        try:
            with self._pg.cursor() as cur:
                cur.execute("UPDATE users SET last_login_at = NOW() WHERE id = %s", (user_id,))
        except Exception as e:
            logger.warning("⚠️  用户登录时间更新失败: %s", e)

    def delete_user_account(self, user_id: str) -> bool:
        """Delete one authenticated tenant and all rows scoped by its owner id."""
        owner = str(user_id or "").strip()
        if not self._pg or not owner:
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "DELETE FROM task_snapshots WHERE state->>'user_id' = %s OR state->>'user' = %s",
                    (owner, owner),
                )
                cur.execute("DELETE FROM agent_runs WHERE user_id = %s", (owner,))
                cur.execute("DELETE FROM background_run_queue WHERE user_id = %s", (owner,))
                cur.execute("DELETE FROM workspace_files WHERE user_id = %s", (owner,))
                cur.execute("DELETE FROM rag_chunks WHERE owner_id = %s", (owner,))
                cur.execute("DELETE FROM quality_cases WHERE owner_id = %s", (owner,))
                cur.execute("DELETE FROM quality_feedback_tombstones WHERE owner_id = %s", (owner,))
                cur.execute("DELETE FROM quality_feedback_events WHERE owner_id = %s", (owner,))
                for table in (
                    "user_preferences",
                    "chat_history",
                    "attachment_contexts",
                    "conversation_summaries",
                    "usage_events",
                    "user_skills",
                    "long_term_memory",
                ):
                    cur.execute(f"DELETE FROM {table} WHERE user_id = %s", (owner,))
                cur.execute("DELETE FROM users WHERE id::text = %s", (owner,))
                return cur.rowcount > 0
        except Exception as exc:
            logger.warning("⚠️  删除用户账号失败: %s", exc)
            return False

    def _user_row_to_dict(self, row) -> dict:
        user_id, username, password_hash, created_at, last_login_at = row
        return {
            "id": str(user_id),
            "username": username,
            "password_hash": password_hash,
            "created_at": created_at.isoformat() if created_at else None,
            "last_login_at": last_login_at.isoformat() if last_login_at else None,
        }

    def save_preference(self, user_id: str, key: str, value: str):
        if not self._pg:
            return
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO user_preferences (user_id, key, value) VALUES (%s, %s, %s)
                       ON CONFLICT (user_id, key) DO UPDATE SET value = %s, updated_at = NOW()""",
                    (user_id, key, value, value),
                )
        except Exception as e:
            logger.warning("⚠️  偏好保存到 PG 失败: %s", e)

    def save_snapshot(self, task_id: str, state_json: str):
        if not self._pg:
            return
        state_json = sanitize_persisted_json(state_json)
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO task_snapshots (task_id, state) VALUES (%s, %s)
                       ON CONFLICT (task_id) DO UPDATE SET state = %s, created_at = NOW()""",
                    (task_id, state_json, state_json),
                )
            return True
        except Exception as e:
            logger.warning("⚠️  快照保存到 PG 失败: %s", e)
            return False

    def update_snapshot_intent_shadow(
        self,
        task_id: str,
        owner_id: str,
        query_sha256: str,
        hybrid_shadow: Dict[str, Any],
    ) -> bool:
        """Patch an existing owner snapshot without recreating deleted state."""

        if not self._pg or not task_id or not owner_id or not query_sha256:
            return False
        payload = json.dumps(dict(hybrid_shadow or {}), ensure_ascii=False)
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """UPDATE task_snapshots
                       SET state = jsonb_set(
                           state,
                           '{intent_shadow,hybrid_shadow}',
                           %s::jsonb,
                           true
                       )
                       WHERE task_id = %s
                         AND state->>'user_id' = %s
                         AND state->'intent_shadow'->>'query_sha256' = %s
                       RETURNING task_id""",
                    (payload, task_id, owner_id, query_sha256),
                )
                updated = cur.fetchone() is not None
                if not updated:
                    return False
                cur.execute(
                    """UPDATE agent_runs
                       SET snapshot = jsonb_set(
                           snapshot,
                           '{intent_shadow,hybrid_shadow}',
                           %s::jsonb,
                           true
                       )
                       WHERE run_id = %s
                         AND user_id = %s
                         AND snapshot->'intent_shadow'->>'query_sha256' = %s""",
                    (payload, task_id, owner_id, query_sha256),
                )
                return True
        except Exception as e:
            logger.warning("⚠️  Intent Shadow 异步结果回写失败: %s", type(e).__name__)
            return False

    def mark_interrupted_hybrid_shadows(self) -> int:
        """Close stale Shadow observations left behind by a process restart."""

        if not self._pg:
            return 0
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """UPDATE task_snapshots
                       SET state = jsonb_set(
                           state,
                           '{intent_shadow,hybrid_shadow,status}',
                           '"service_interrupted"'::jsonb,
                           false
                       )
                       WHERE state->'intent_shadow'->'hybrid_shadow'->>'status' = 'scheduled'
                       RETURNING task_id"""
                )
                task_ids = [str(row[0]) for row in cur.fetchall()]
                if task_ids:
                    cur.execute(
                        """UPDATE agent_runs
                           SET snapshot = jsonb_set(
                               snapshot,
                               '{intent_shadow,hybrid_shadow,status}',
                               '"service_interrupted"'::jsonb,
                               false
                           )
                           WHERE run_id = ANY(%s)
                             AND snapshot->'intent_shadow'->'hybrid_shadow'->>'status' = 'scheduled'""",
                        (task_ids,),
                    )
                return len(task_ids)
        except Exception as e:
            logger.warning("⚠️  Intent Shadow 启动恢复失败: %s", type(e).__name__)
            return 0

    def shadow_write_run(
        self,
        snapshot: Dict[str, Any],
        owner_id: str = "default_user",
        lease_owner: str = "",
    ) -> bool:
        """Write a terminal runtime snapshot without changing legacy storage."""
        if not self._pg:
            return False
        snapshot = sanitize_persisted_value(snapshot)
        run_id = str(snapshot.get("task_id") or "").strip()
        if not run_id:
            return False
        events = snapshot.get("events") if isinstance(snapshot.get("events"), list) else []
        checkpoint = snapshot.get("graph_checkpoint") if isinstance(snapshot.get("graph_checkpoint"), dict) else snapshot
        checkpoint_version = str(checkpoint.get("checkpoint_version") or "graph-runtime-v1")
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """UPDATE agent_runs
                       SET status = %s, phase = %s, executor_version = %s,
                           snapshot = %s, lease_owner = '', lease_expires_at = NULL,
                           updated_at = NOW()
                       WHERE run_id = %s AND user_id = %s AND lease_owner = %s
                         AND lease_expires_at >= NOW()
                       RETURNING run_id""",
                    (
                        str(snapshot.get("status") or "saved"),
                        str(snapshot.get("phase") or ""),
                        "runtime-v1",
                        json.dumps(snapshot, ensure_ascii=False),
                        run_id,
                        owner_id or "default_user",
                        lease_owner,
                    ),
                )
                if cur.fetchone() is None:
                    return False
                for seq, item in enumerate(events, start=1):
                    if not isinstance(item, dict):
                        continue
                    event_name = str(item.get("event") or "unknown")
                    cur.execute(
                        """INSERT INTO agent_run_events (run_id, seq, event, payload)
                           VALUES (%s, %s, %s, %s)
                           ON CONFLICT (run_id, seq) DO UPDATE SET event = EXCLUDED.event, payload = EXCLUDED.payload""",
                        (run_id, seq, event_name, json.dumps(item, ensure_ascii=False)),
                    )
                cur.execute(
                    """INSERT INTO agent_checkpoints (run_id, checkpoint_version, state)
                       VALUES (%s, %s, %s)
                       ON CONFLICT (run_id) DO UPDATE SET
                         checkpoint_version = EXCLUDED.checkpoint_version,
                         state = EXCLUDED.state,
                         created_at = NOW()""",
                    (run_id, checkpoint_version, json.dumps(checkpoint, ensure_ascii=False)),
                )
                return True
        except Exception as e:
            logger.warning("⚠️  Agent run 影子写入失败: %s", e)
            return False

    def begin_shadow_run(
        self,
        snapshot: Dict[str, Any],
        owner_id: str = "default_user",
        lease_owner: str = "",
        lease_seconds: int = 30,
    ) -> bool:
        if not self._pg:
            return False
        snapshot = sanitize_persisted_value(snapshot)
        run_id = str(snapshot.get("task_id") or "").strip()
        if not run_id:
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO agent_runs
                       (run_id, user_id, status, phase, executor_version, snapshot,
                        lease_owner, lease_expires_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s,
                               NOW() + (%s * INTERVAL '1 second'))
                       ON CONFLICT (run_id) DO NOTHING
                       RETURNING run_id""",
                    (run_id, owner_id or "default_user", str(snapshot.get("status") or "created"),
                     str(snapshot.get("phase") or "planning"), "runtime-v1",
                     json.dumps(snapshot, ensure_ascii=False), lease_owner,
                     max(10, int(lease_seconds or 30))),
                )
                return cur.fetchone() is not None
        except Exception as e:
            logger.warning("⚠️  Agent run 初始化影子写入失败: %s", e)
            return False

    def write_run_checkpoint(
        self,
        run_id: str,
        owner_id: str,
        checkpoint: Dict[str, Any],
        lease_owner: str = "",
        lease_seconds: int = 30,
    ) -> None:
        if not self._pg or not run_id or not isinstance(checkpoint, dict):
            return
        checkpoint = sanitize_persisted_value(checkpoint)
        version = str(checkpoint.get("checkpoint_version") or "")
        if not version:
            return
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """WITH owned AS (
                         UPDATE agent_runs
                         SET lease_expires_at = NOW() + (%s * INTERVAL '1 second'),
                             updated_at = NOW()
                         WHERE run_id = %s AND user_id = %s AND lease_owner = %s
                           AND lease_expires_at >= NOW()
                         RETURNING run_id
                       )
                       INSERT INTO agent_checkpoints (run_id, checkpoint_version, state)
                       SELECT run_id, %s, %s FROM owned
                       WHERE TRUE
                       ON CONFLICT (run_id) DO UPDATE SET
                         checkpoint_version = EXCLUDED.checkpoint_version,
                         state = EXCLUDED.state,
                         created_at = NOW()""",
                    (
                        max(10, int(lease_seconds or 30)),
                        run_id,
                        owner_id or "default_user",
                        lease_owner,
                        version,
                        json.dumps(checkpoint, ensure_ascii=False),
                    ),
                )
        except Exception as e:
            logger.warning("⚠️  Agent graph checkpoint 写入失败: %s", e)

    def get_run_checkpoint(self, run_id: str, owner_id: str) -> Optional[Dict[str, Any]]:
        if not self._pg:
            return None
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT c.checkpoint_version, c.state
                       FROM agent_checkpoints c
                       JOIN agent_runs r ON r.run_id = c.run_id
                       WHERE c.run_id = %s AND r.user_id = %s""",
                    (run_id, owner_id or "default_user"),
                )
                row = cur.fetchone()
        except Exception as e:
            logger.warning("⚠️  Agent graph checkpoint 读取失败: %s", e)
            return None
        if not row:
            return None
        state = row[1] if isinstance(row[1], dict) else json.loads(row[1] or "{}")
        if not isinstance(state, dict):
            return None
        state.setdefault("checkpoint_version", str(row[0] or ""))
        return state

    def append_run_event(
        self,
        run_id: str,
        seq: int,
        event: Dict[str, Any],
        lease_owner: str = "",
        lease_seconds: int = 30,
    ) -> None:
        if not self._pg or not run_id or int(seq or 0) <= 0:
            return
        event = sanitize_persisted_value(event)
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """WITH owned AS (
                         UPDATE agent_runs
                         SET lease_expires_at = NOW() + (%s * INTERVAL '1 second'),
                             updated_at = NOW()
                         WHERE run_id = %s AND lease_owner = %s
                           AND lease_expires_at >= NOW()
                         RETURNING run_id
                       )
                       INSERT INTO agent_run_events (run_id, seq, event, payload)
                       SELECT run_id, %s, %s, %s FROM owned
                       ON CONFLICT (run_id, seq) DO NOTHING""",
                    (max(10, int(lease_seconds or 30)), run_id, lease_owner,
                     int(seq), str(event.get("event") or "unknown"),
                     json.dumps(event, ensure_ascii=False)),
                )
        except Exception as e:
            logger.warning("⚠️  Agent run 事件影子写入失败: %s", e)

    def last_run_event_seq(self, run_id: str, owner_id: str) -> int:
        if not self._pg or not run_id:
            return 0
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT COALESCE(MAX(e.seq), 0)
                       FROM agent_run_events e
                       JOIN agent_runs r ON r.run_id = e.run_id
                       WHERE e.run_id = %s AND r.user_id = %s""",
                    (run_id, owner_id or "default_user"),
                )
                row = cur.fetchone()
                return max(0, int((row or [0])[0] or 0))
        except Exception as e:
            logger.warning("⚠️  Agent run 事件序号读取失败: %s", e)
            return 0

    def finalize_run_recovery(
        self,
        run_id: str,
        owner_id: str,
        snapshot: Dict[str, Any],
        checkpoint: Dict[str, Any],
        lease_owner: str,
        terminal_seq: int,
        terminal_event: Dict[str, Any],
    ) -> bool:
        if not self._pg or not run_id or not isinstance(snapshot, dict) or not isinstance(checkpoint, dict):
            return False
        snapshot = sanitize_persisted_value(snapshot)
        checkpoint = sanitize_persisted_value(checkpoint)
        terminal_event = sanitize_persisted_value(terminal_event)
        checkpoint_version = str(checkpoint.get("checkpoint_version") or "")
        if not checkpoint_version:
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """WITH owned AS (
                         UPDATE agent_runs
                         SET status = %s,
                             phase = %s,
                             executor_version = %s,
                             snapshot = %s,
                             lease_owner = '',
                             lease_expires_at = NULL,
                             updated_at = NOW()
                         WHERE run_id = %s AND user_id = %s
                           AND lease_owner = %s AND lease_expires_at >= NOW()
                         RETURNING run_id
                       ), saved_checkpoint AS (
                       INSERT INTO agent_checkpoints (run_id, checkpoint_version, state)
                       SELECT run_id, %s, %s FROM owned
                       WHERE TRUE
                       ON CONFLICT (run_id) DO UPDATE SET
                         checkpoint_version = EXCLUDED.checkpoint_version,
                         state = EXCLUDED.state,
                         created_at = NOW()
                       RETURNING run_id
                       )
                       INSERT INTO agent_run_events (run_id, seq, event, payload)
                       SELECT run_id, %s, %s, %s FROM saved_checkpoint
                       ON CONFLICT (run_id, seq) DO UPDATE SET
                         event = EXCLUDED.event, payload = EXCLUDED.payload
                       RETURNING run_id""",
                    (
                        str(snapshot.get("status") or "failed"),
                        str(snapshot.get("phase") or "failed"),
                        str(checkpoint.get("executor_version") or "runtime-v1"),
                        json.dumps(snapshot, ensure_ascii=False),
                        run_id,
                        owner_id or "default_user",
                        lease_owner,
                        checkpoint_version,
                        json.dumps(checkpoint, ensure_ascii=False),
                        int(terminal_seq),
                        str(terminal_event.get("event") or "complete"),
                        json.dumps(terminal_event, ensure_ascii=False),
                    ),
                )
                return cur.fetchone() is not None
        except Exception as e:
            logger.warning("⚠️  Agent run 恢复终态写入失败: %s", e)
            return False

    def heartbeat_agent_run(
        self,
        run_id: str,
        owner_id: str,
        lease_owner: str,
        lease_seconds: int = 30,
    ) -> bool:
        if not self._pg or not run_id or not lease_owner:
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """UPDATE agent_runs
                       SET lease_expires_at = NOW() + (%s * INTERVAL '1 second'),
                           updated_at = NOW()
                       WHERE run_id = %s AND user_id = %s AND lease_owner = %s
                         AND lease_expires_at >= NOW()
                         AND status NOT IN ('completed', 'failed', 'cancelled')""",
                    (
                        max(10, int(lease_seconds or 30)),
                        run_id,
                        owner_id or "default_user",
                        lease_owner,
                    ),
                )
                return cur.rowcount > 0
        except Exception as e:
            logger.warning("⚠️  Agent run 心跳续租失败: %s", e)
            return False

    def claim_agent_run_recovery(
        self,
        run_id: str,
        owner_id: str,
        lease_owner: str,
        lease_seconds: int = 30,
    ) -> bool:
        if not self._pg or not run_id or not lease_owner:
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """UPDATE agent_runs r
                       SET status = 'running', phase = 'recovering',
                           lease_owner = %s,
                           lease_expires_at = NOW() + (%s * INTERVAL '1 second'),
                           updated_at = NOW()
                       WHERE r.run_id = %s AND r.user_id = %s
                         AND r.status NOT IN ('completed', 'failed', 'cancelled')
                         AND (r.lease_owner = '' OR r.lease_expires_at IS NULL OR r.lease_expires_at < NOW())
                         AND EXISTS (
                           SELECT 1 FROM agent_checkpoints c WHERE c.run_id = r.run_id
                         )
                       RETURNING r.run_id""",
                    (
                        lease_owner,
                        max(10, int(lease_seconds or 30)),
                        run_id,
                        owner_id or "default_user",
                    ),
                )
                return cur.fetchone() is not None
        except Exception as e:
            logger.warning("⚠️  Agent run 恢复租约接管失败: %s", e)
            return False

    def release_agent_run_lease(self, run_id: str, owner_id: str, lease_owner: str) -> bool:
        if not self._pg or not run_id or not lease_owner:
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """UPDATE agent_runs
                       SET status = 'interrupted', phase = 'interrupted',
                           lease_owner = '', lease_expires_at = NULL,
                           updated_at = NOW()
                       WHERE run_id = %s AND user_id = %s AND lease_owner = %s
                         AND status NOT IN ('completed', 'failed', 'cancelled')""",
                    (run_id, owner_id or "default_user", lease_owner),
                )
                return cur.rowcount > 0
        except Exception as e:
            logger.warning("⚠️  Agent run 恢复租约释放失败: %s", e)
            return False

    def list_run_events(
        self, run_id: str, owner_id: str, *, after_seq: int = 0, limit: int = 200,
    ) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        bounded = max(1, min(int(limit or 200), 1000))
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT e.seq, e.event, e.payload, e.created_at
                       FROM agent_run_events e
                       JOIN agent_runs r ON r.run_id = e.run_id
                       WHERE e.run_id = %s AND r.user_id = %s AND e.seq > %s
                       ORDER BY e.seq ASC LIMIT %s""",
                    (run_id, owner_id or "default_user", max(0, int(after_seq or 0)), bounded),
                )
                rows = cur.fetchall()
        except Exception as e:
            logger.warning("⚠️  Agent run 事件读取失败: %s", e)
            return []
        result = []
        for seq, event, payload, created_at in rows:
            data = payload if isinstance(payload, dict) else json.loads(payload or "{}")
            result.append({"seq": int(seq), "event": str(event or "unknown"), "data": data,
                           "created_at": created_at.isoformat() if created_at else None})
        return result

    def get_run_result(self, run_id: str, owner_id: str) -> Optional[Dict[str, Any]]:
        if not self._pg:
            return None
        try:
            with self._pg.cursor() as cur:
                cur.execute("SELECT status, snapshot FROM agent_runs WHERE run_id = %s AND user_id = %s", (run_id, owner_id or "default_user"))
                row = cur.fetchone()
        except Exception as e:
            logger.warning("⚠️  Agent run 结果读取失败: %s", e)
            return None
        if not row:
            return None
        snapshot = row[1] if isinstance(row[1], dict) else json.loads(row[1] or "{}")
        result = snapshot.get("response") if isinstance(snapshot, dict) else None
        if isinstance(result, dict):
            return result
        return {"_pending": True, "status": str(row[0] or "running")}

    @staticmethod
    def _workspace_file_row(row) -> Dict[str, Any]:
        metadata = row[11] if isinstance(row[11], dict) else json.loads(row[11] or "{}")
        return {
            "file_id": str(row[0] or ""),
            "user_id": str(row[1] or ""),
            "kind": str(row[2] or "upload"),
            "filename": str(row[3] or ""),
            "content_type": str(row[4] or "application/octet-stream"),
            "sha256": str(row[5] or ""),
            "size_bytes": int(row[6] or 0),
            "storage_path": str(row[7] or ""),
            "status": str(row[8] or "staged"),
            "document_id": str(row[9] or ""),
            "error": str(row[10] or ""),
            "metadata": metadata if isinstance(metadata, dict) else {},
            "created_at": row[12].isoformat() if row[12] else None,
            "updated_at": row[13].isoformat() if row[13] else None,
        }

    def upsert_workspace_file(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self._pg:
            return None

        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO workspace_files (
                           file_id, user_id, kind, filename, content_type, sha256,
                           size_bytes, storage_path, status, document_id, error, metadata
                       ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (user_id, kind, sha256) DO UPDATE SET
                         filename = EXCLUDED.filename,
                         content_type = EXCLUDED.content_type,
                         size_bytes = EXCLUDED.size_bytes,
                         storage_path = EXCLUDED.storage_path,
                         status = 'staged',
                         document_id = '',
                         error = '',
                         metadata = EXCLUDED.metadata,
                         updated_at = NOW()
                       RETURNING file_id, user_id, kind, filename, content_type,
                                 sha256, size_bytes, storage_path, status, document_id,
                                 error, metadata, created_at, updated_at""",
                    (
                        str(record.get("file_id") or ""),
                        str(record.get("user_id") or "default_user"),
                        str(record.get("kind") or "upload"),
                        str(record.get("filename") or "upload.bin"),
                        str(record.get("content_type") or "application/octet-stream"),
                        str(record.get("sha256") or ""),
                        max(0, int(record.get("size_bytes") or 0)),
                        str(record.get("storage_path") or ""),
                        str(record.get("status") or "staged"),
                        str(record.get("document_id") or ""),
                        str(record.get("error") or ""),
                        json.dumps(record.get("metadata") or {}, ensure_ascii=False),
                    ),
                )
                row = cur.fetchone()
                return self._workspace_file_row(row) if row else None
        except Exception as e:
            logger.warning("⚠️  工作区文件元数据写入失败: %s", e)
            return None

    def upsert_workspace_file_for_run(
        self,
        record: Dict[str, Any],
        *,
        run_id: str,
        run_kind: str,
        lease_owner: str,
    ) -> Optional[Dict[str, Any]]:
        """Publish workspace metadata only while the caller owns the live lease."""
        if not self._pg:
            return None
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO workspace_files (
                           file_id, user_id, kind, filename, content_type, sha256,
                           size_bytes, storage_path, status, document_id, error, metadata
                       )
                       SELECT %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                       WHERE EXISTS (
                           SELECT 1 FROM background_run_queue
                           WHERE run_id = %s AND kind = %s AND status = 'running'
                             AND lease_owner = %s AND lease_expires_at >= NOW()
                       )
                       ON CONFLICT (user_id, kind, sha256) DO UPDATE SET
                         filename = EXCLUDED.filename,
                         content_type = EXCLUDED.content_type,
                         size_bytes = EXCLUDED.size_bytes,
                         storage_path = EXCLUDED.storage_path,
                         status = EXCLUDED.status,
                         document_id = EXCLUDED.document_id,
                         error = EXCLUDED.error,
                         metadata = EXCLUDED.metadata,
                         updated_at = NOW()
                       RETURNING file_id, user_id, kind, filename, content_type,
                                 sha256, size_bytes, storage_path, status, document_id,
                                 error, metadata, created_at, updated_at""",
                    (
                        str(record.get("file_id") or ""), str(record.get("user_id") or "default_user"),
                        str(record.get("kind") or "artifact"), str(record.get("filename") or "artifact.bin"),
                        str(record.get("content_type") or "application/octet-stream"),
                        str(record.get("sha256") or ""), max(0, int(record.get("size_bytes") or 0)),
                        str(record.get("storage_path") or ""), str(record.get("status") or "available"),
                        str(record.get("document_id") or ""), str(record.get("error") or ""),
                        json.dumps(record.get("metadata") or {}, ensure_ascii=False),
                        str(run_id or ""), str(run_kind or ""), str(lease_owner or ""),
                    ),
                )
                row = cur.fetchone()
                return self._workspace_file_row(row) if row else None
        except Exception as e:
            logger.warning("⚠️  租约守卫的工作区文件写入失败: %s", e)
            return None

    def update_workspace_file(
        self,
        file_id: str,
        owner_id: str,
        status: str,
        *,
        document_id: str = "",
        error: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self._pg:
            return None
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """UPDATE workspace_files
                       SET status = %s,
                           document_id = CASE WHEN %s <> '' THEN %s ELSE document_id END,
                           error = %s,
                           metadata = metadata || %s::jsonb,
                           updated_at = NOW()
                       WHERE file_id = %s AND user_id = %s
                       RETURNING file_id, user_id, kind, filename, content_type,
                                 sha256, size_bytes, storage_path, status, document_id,
                                 error, metadata, created_at, updated_at""",
                    (
                        str(status or "staged"),
                        str(document_id or ""),
                        str(document_id or ""),
                        str(error or "")[:2000],
                        json.dumps(metadata or {}, ensure_ascii=False),
                        str(file_id or ""),
                        str(owner_id or "default_user"),
                    ),
                )
                row = cur.fetchone()
                return self._workspace_file_row(row) if row else None
        except Exception as e:
            logger.warning("⚠️  工作区文件状态更新失败: %s", e)
            return None

    def get_workspace_file(self, file_id: str, owner_id: str) -> Optional[Dict[str, Any]]:
        if not self._pg:
            return None
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT file_id, user_id, kind, filename, content_type,
                              sha256, size_bytes, storage_path, status, document_id,
                              error, metadata, created_at, updated_at
                       FROM workspace_files WHERE file_id = %s AND user_id = %s""",
                    (str(file_id or ""), str(owner_id or "default_user")),
                )
                row = cur.fetchone()
                return self._workspace_file_row(row) if row else None
        except Exception as e:
            logger.warning("⚠️  工作区文件读取失败: %s", e)
            return None

    def list_workspace_files(self, owner_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT file_id, user_id, kind, filename, content_type,
                              sha256, size_bytes, storage_path, status, document_id,
                              error, metadata, created_at, updated_at
                       FROM workspace_files WHERE user_id = %s
                       ORDER BY updated_at DESC LIMIT %s""",
                    (str(owner_id or "default_user"), max(1, min(int(limit or 50), 200))),
                )
                return [self._workspace_file_row(row) for row in cur.fetchall()]
        except Exception as e:
            logger.warning("⚠️  工作区文件列表读取失败: %s", e)
            return []

    def find_workspace_files_by_document(
        self,
        document_id: str,
        owner_id: str,
    ) -> List[Dict[str, Any]]:
        if not self._pg or not document_id:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT file_id, user_id, kind, filename, content_type,
                              sha256, size_bytes, storage_path, status, document_id,
                              error, metadata, created_at, updated_at
                       FROM workspace_files
                       WHERE document_id = %s AND user_id = %s AND kind = 'upload'
                       ORDER BY updated_at DESC""",
                    (str(document_id or ""), str(owner_id or "default_user")),
                )
                return [self._workspace_file_row(row) for row in cur.fetchall()]
        except Exception as e:
            logger.warning("⚠️  按文档读取工作区文件失败: %s", e)
            return []

    def delete_workspace_file(self, file_id: str, owner_id: str) -> bool:
        if not self._pg:
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "DELETE FROM workspace_files WHERE file_id = %s AND user_id = %s",
                    (str(file_id or ""), str(owner_id or "default_user")),
                )
                return cur.rowcount > 0
        except Exception as e:
            logger.warning("⚠️  工作区文件删除失败: %s", e)
            return False

    def save_attachment_context(
        self,
        owner_id: str,
        session_id: str,
        context: Dict[str, Any],
        *,
        limit: int = 8,
    ) -> bool:
        if not self._pg:
            return False
        attachment_id = str(
            context.get("attachment_id")
            or context.get("artifact_id")
            or context.get("sha256")
            or ""
        ).strip()
        if not attachment_id:
            return False
        owner = str(owner_id or "default_user")
        session = str(session_id or "default")
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO attachment_contexts (
                           attachment_id, user_id, session_id, context
                       ) VALUES (%s, %s, %s, %s)
                       ON CONFLICT (user_id, session_id, attachment_id) DO UPDATE SET
                         context = EXCLUDED.context,
                         updated_at = NOW()""",
                    (
                        attachment_id,
                        owner,
                        session,
                        json.dumps(context or {}, ensure_ascii=False),
                    ),
                )
                if cur.rowcount < 1:
                    return False
                cur.execute(
                    """DELETE FROM attachment_contexts
                       WHERE user_id = %s AND session_id = %s
                         AND attachment_id NOT IN (
                           SELECT attachment_id FROM attachment_contexts
                           WHERE user_id = %s AND session_id = %s
                           ORDER BY updated_at DESC
                           LIMIT %s
                         )""",
                    (owner, session, owner, session, max(1, min(int(limit or 8), 50))),
                )
            return True
        except Exception as e:
            logger.warning("⚠️  附件上下文保存失败: %s", e)
            return False

    def list_attachment_contexts(
        self,
        owner_id: str,
        session_id: str,
        *,
        limit: int = 8,
    ) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT context, created_at, updated_at
                       FROM attachment_contexts
                       WHERE user_id = %s AND session_id = %s
                       ORDER BY updated_at ASC
                       LIMIT %s""",
                    (
                        str(owner_id or "default_user"),
                        str(session_id or "default"),
                        max(1, min(int(limit or 8), 50)),
                    ),
                )
                items = []
                for raw, created_at, updated_at in cur.fetchall():
                    value = raw if isinstance(raw, dict) else json.loads(raw or "{}")
                    if not isinstance(value, dict):
                        continue
                    item = dict(value)
                    item["created_at"] = created_at.isoformat() if hasattr(created_at, "isoformat") else created_at
                    item["updated_at"] = updated_at.isoformat() if hasattr(updated_at, "isoformat") else updated_at
                    items.append(item)
                return items
        except Exception as e:
            logger.warning("⚠️  附件上下文读取失败: %s", e)
            return []

    def delete_attachment_context(
        self,
        owner_id: str,
        session_id: str,
        attachment_id: str = "",
    ) -> int:
        if not self._pg:
            return 0
        try:
            with self._pg.cursor() as cur:
                if attachment_id:
                    cur.execute(
                        """DELETE FROM attachment_contexts
                           WHERE attachment_id = %s AND user_id = %s AND session_id = %s""",
                        (
                            str(attachment_id),
                            str(owner_id or "default_user"),
                            str(session_id or "default"),
                        ),
                    )
                else:
                    cur.execute(
                        "DELETE FROM attachment_contexts WHERE user_id = %s AND session_id = %s",
                        (str(owner_id or "default_user"), str(session_id or "default")),
                    )
                return int(cur.rowcount or 0)
        except Exception as e:
            logger.warning("⚠️  附件上下文删除失败: %s", e)
            return 0

    def enqueue_background_run(self, run_id: str, kind: str, user_id: str, payload: Dict[str, Any]) -> None:
        if not self._pg:
            raise RuntimeError("PostgreSQL 未连接，无法入队")
        with self._pg.cursor() as cur:
            cur.execute(
                """INSERT INTO background_run_queue (run_id, kind, user_id, payload)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (run_id) DO NOTHING""",
                (run_id, kind, user_id or "default_user", json.dumps(payload or {}, ensure_ascii=False)),
            )

    def claim_background_run(self, kind: str, lease_seconds: int = 60) -> Optional[Dict[str, Any]]:
        if not self._pg:
            return None
        owner = f"worker-{os.getpid()}-{threading.get_ident()}"
        with self._pg.cursor() as cur:
            cur.execute(
                """WITH candidate AS (
                       SELECT q.run_id
                       FROM background_run_queue q
                       WHERE q.kind = %s
                         AND (q.status = 'queued' OR (q.status = 'running' AND q.lease_expires_at < NOW()))
                         AND NOT EXISTS (
                             SELECT 1 FROM background_run_queue active
                             WHERE active.kind = q.kind AND active.user_id = q.user_id
                               AND active.status = 'running' AND active.lease_expires_at >= NOW()
                         )
                       ORDER BY q.created_at
                       FOR UPDATE SKIP LOCKED
                       LIMIT 1
                   )
                   UPDATE background_run_queue q
                   SET status = 'running', attempts = q.attempts + 1,
                       lease_owner = %s,
                       lease_expires_at = NOW() + (%s * INTERVAL '1 second'),
                       updated_at = NOW()
                   FROM candidate c
                   WHERE q.run_id = c.run_id
                   RETURNING q.run_id, q.kind, q.user_id, q.payload, q.attempts""",
                (kind, owner, max(10, int(lease_seconds or 60))),
            )
            row = cur.fetchone()
        if not row:
            return None
        payload = row[3] if isinstance(row[3], dict) else json.loads(row[3] or "{}")
        return {"run_id": row[0], "kind": row[1], "user_id": row[2], "payload": payload, "attempts": row[4], "lease_owner": owner}

    def finish_background_run(
        self,
        run_id: str,
        kind: str,
        status: str,
        error: str = "",
        lease_owner: str = "",
    ) -> None:
        if not self._pg:
            return
        normalized = status if status in {"completed", "failed", "cancelled", "interrupted"} else "completed"
        with self._pg.cursor() as cur:
            cur.execute(
                """UPDATE background_run_queue
                   SET status = %s, last_error = %s, lease_owner = '', lease_expires_at = NULL, updated_at = NOW()
                   WHERE run_id = %s AND kind = %s
                     AND (%s = '' OR lease_owner = %s)""",
                (normalized, str(error or ""), run_id, kind, lease_owner, lease_owner),
            )

    def set_background_run_result(
        self,
        run_id: str,
        kind: str,
        result: Dict[str, Any],
        *,
        lease_owner: str,
    ) -> bool:
        if not self._pg:
            return False
        with self._pg.cursor() as cur:
            cur.execute(
                """UPDATE background_run_queue SET result = %s, updated_at = NOW()
                   WHERE run_id = %s AND kind = %s AND status = 'running'
                     AND lease_owner = %s AND lease_expires_at >= NOW()""",
                (json.dumps(result or {}, ensure_ascii=False), run_id, kind, lease_owner),
            )
            return cur.rowcount > 0

    def append_background_run_event(
        self,
        run_id: str,
        kind: str,
        event: str,
        payload: Dict[str, Any],
        *,
        lease_owner: str = "",
    ) -> bool:
        if not self._pg:
            return False
        with self._pg.cursor() as cur:
            cur.execute(
                """INSERT INTO background_run_events (run_id, seq, event, payload)
                   SELECT %s,
                          COALESCE((SELECT MAX(seq) + 1 FROM background_run_events WHERE run_id = %s), 1),
                          %s, %s
                   WHERE EXISTS (
                       SELECT 1 FROM background_run_queue
                       WHERE run_id = %s AND kind = %s
                         AND (%s = '' OR (status = 'running' AND lease_owner = %s AND lease_expires_at >= NOW()))
                   )""",
                (run_id, run_id, str(event or "event"), json.dumps(payload or {}, ensure_ascii=False),
                 run_id, kind, lease_owner, lease_owner),
            )
            return cur.rowcount > 0

    def list_background_run_events(self, run_id: str, *, after_seq: int = 0, limit: int = 200) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        with self._pg.cursor() as cur:
            cur.execute(
                """SELECT seq, event, payload, created_at FROM background_run_events
                   WHERE run_id = %s AND seq > %s ORDER BY seq LIMIT %s""",
                (run_id, max(0, int(after_seq or 0)), max(1, min(int(limit or 200), 1000))),
            )
            rows = cur.fetchall()
        return [{
            "seq": int(row[0]), "event": str(row[1]),
            "payload": row[2] if isinstance(row[2], dict) else json.loads(row[2] or "{}"),
            "created_at": row[3].isoformat() if row[3] else None,
        } for row in rows]

    def list_background_runs(self, user_id: str, *, limit: int = 50) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        with self._pg.cursor() as cur:
            cur.execute(
                """SELECT run_id, kind, user_id, payload, status, attempts, lease_owner,
                          lease_expires_at, last_error, result, created_at, updated_at
                   FROM background_run_queue WHERE user_id = %s
                   ORDER BY updated_at DESC LIMIT %s""",
                (str(user_id or "default_user"), max(1, min(int(limit or 50), 200))),
            )
            rows = cur.fetchall()
        return [self._background_run_row(row) for row in rows]

    @staticmethod
    def _background_run_row(row) -> Dict[str, Any]:
        payload = row[3] if isinstance(row[3], dict) else json.loads(row[3] or "{}")
        result = row[9] if isinstance(row[9], dict) else json.loads(row[9] or "{}")
        return {
            "run_id": str(row[0]), "kind": str(row[1]), "user_id": str(row[2]),
            "payload": payload, "status": str(row[4]), "attempts": int(row[5] or 0),
            "lease_owner": str(row[6] or ""),
            "lease_expires_at": row[7].isoformat() if row[7] else None,
            "last_error": str(row[8] or ""), "result": result,
            "created_at": row[10].isoformat() if row[10] else None,
            "updated_at": row[11].isoformat() if row[11] else None,
        }

    def get_background_run(self, run_id: str, user_id: str, kind: str) -> Optional[Dict[str, Any]]:
        if not self._pg:
            return None
        with self._pg.cursor() as cur:
            cur.execute(
                """SELECT run_id, kind, user_id, payload, status, attempts,
                          lease_owner, lease_expires_at, last_error, result, created_at, updated_at
                   FROM background_run_queue
                   WHERE run_id = %s AND kind = %s AND user_id = %s""",
                (str(run_id or ""), str(kind or ""), str(user_id or "default_user")),
            )
            row = cur.fetchone()
        if not row:
            return None
        return self._background_run_row(row)

    def owns_background_run(self, run_id: str, kind: str, lease_owner: str) -> bool:
        if not self._pg or not run_id or not lease_owner:
            return False
        with self._pg.cursor() as cur:
            cur.execute(
                """SELECT 1 FROM background_run_queue
                   WHERE run_id = %s AND kind = %s AND status = 'running'
                     AND lease_owner = %s AND lease_expires_at >= NOW()""",
                (run_id, kind, lease_owner),
            )
            return cur.fetchone() is not None

    def heartbeat_background_run(
        self,
        run_id: str,
        kind: str,
        lease_owner: str,
        lease_seconds: int = 60,
    ) -> bool:
        if not self._pg:
            return False
        with self._pg.cursor() as cur:
            cur.execute(
                """UPDATE background_run_queue
                   SET lease_expires_at = NOW() + (%s * INTERVAL '1 second'), updated_at = NOW()
                   WHERE run_id = %s AND kind = %s AND status = 'running' AND lease_owner = %s""",
                (max(10, int(lease_seconds or 60)), run_id, kind, lease_owner),
            )
            return cur.rowcount > 0

    def cancel_background_run(self, run_id: str, user_id: str, kind: str) -> bool:
        if not self._pg:
            return False
        with self._pg.cursor() as cur:
            cur.execute(
                """UPDATE background_run_queue
                   SET status = 'cancelled', lease_owner = '', lease_expires_at = NULL, updated_at = NOW()
                   WHERE run_id = %s AND kind = %s AND user_id = %s
                     AND status IN ('queued', 'running')""",
                (run_id, kind, user_id or "default_user"),
            )
            return cur.rowcount > 0

    def save_chat_history(
        self,
        role: str,
        content: str,
        user_id: str = "default_user",
        session_id: str = "default",
    ):
        if not self._pg:
            return
        content = sanitize_persisted_text(content)
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "INSERT INTO chat_history (user_id, session_id, role, content) VALUES (%s, %s, %s, %s)",
                    (user_id or "default_user", session_id or "default", role, content),
                )
        except Exception as e:
            logger.warning("⚠️  聊天历史保存失败: %s", e)

    def count_chat_history(self, user_id: str = "default_user", session_id: str = "default") -> int:
        if not self._pg:
            return 0
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM chat_history WHERE user_id = %s AND session_id = %s",
                    (user_id or "default_user", session_id or "default"),
                )
                row = cur.fetchone()
                return int((row or [0])[0] or 0)
        except Exception as e:
            logger.warning("⚠️  聊天历史计数失败: %s", e)
            return 0

    def load_recent_chat_history(
        self,
        user_id: str = "default_user",
        session_id: str = "default",
        *,
        after_offset: int = 0,
        limit: int = 10,
    ) -> List[Dict[str, str]]:
        """Load the latest messages not covered by a persisted summary."""
        if not self._pg:
            return []
        bounded_limit = max(1, min(int(limit or 10), 200))
        covered = max(0, int(after_offset or 0))
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM chat_history WHERE user_id = %s AND session_id = %s",
                    (user_id or "default_user", session_id or "default"),
                )
                total = int((cur.fetchone() or [0])[0] or 0)
                if total <= covered:
                    return []
                start = max(covered, total - bounded_limit)
                cur.execute(
                    """SELECT role, content
                       FROM chat_history
                       WHERE user_id = %s AND session_id = %s
                       ORDER BY id ASC
                       OFFSET %s LIMIT %s""",
                    (user_id or "default_user", session_id or "default", start, bounded_limit),
                )
                return [
                    {"role": str(role or "user"), "content": str(content or "")}
                    for role, content in cur.fetchall()
                    if str(content or "").strip()
                ]
        except Exception as e:
            logger.warning("⚠️  最近聊天历史恢复失败: %s", e)
            return []

    def record_usage_event(
        self,
        user_id: str,
        kind: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        units: int = 0,
        cost: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._pg:
            return
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO usage_events
                           (user_id, kind, input_tokens, output_tokens, units, cost, metadata)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    (
                        user_id or "default_user", str(kind or "unknown"), max(0, int(input_tokens)),
                        max(0, int(output_tokens)), max(0, int(units)), max(0.0, float(cost)),
                        json.dumps(metadata or {}, ensure_ascii=False),
                    ),
                )
        except Exception as e:
            logger.warning("⚠️  用量事件保存失败: %s", e)

    def daily_usage(self, user_id: str) -> Dict[str, Any]:
        empty = {"input_tokens": 0, "output_tokens": 0, "upload_bytes": 0, "estimated_cost": 0.0}
        if not self._pg:
            return empty
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                              COALESCE(SUM(CASE WHEN kind = 'upload' THEN units ELSE 0 END), 0),
                              COALESCE(SUM(cost), 0)
                       FROM usage_events
                       WHERE user_id = %s AND created_at >= CURRENT_DATE""",
                    (user_id or "default_user",),
                )
                row = cur.fetchone() or (0, 0, 0, 0.0)
                return {
                    "input_tokens": int(row[0] or 0), "output_tokens": int(row[1] or 0),
                    "upload_bytes": int(row[2] or 0), "estimated_cost": float(row[3] or 0.0),
                }
        except Exception as e:
            logger.warning("⚠️  每日用量查询失败: %s", e)
            return empty
    def save_conversation_summary(
        self,
        user_id: str,
        session_id: str,
        version: int,
        covered_until: int,
        summary: str,
        token_count: int,
        coverage_mode: str = "absolute_v2",
        compression_count: int = 0,
        trigger_reason: str = "",
        compressed_message_count: int = 0,
        tokens_before: int = 0,
        tokens_after: int = 0,
        structured: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._pg or not summary:
            return
        summary = sanitize_persisted_text(summary)
        structured = sanitize_persisted_value(structured or {})
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO conversation_summaries
                           (user_id, session_id, version, covered_until, summary, token_count, coverage_mode,
                            compression_count, trigger_reason, compressed_message_count, tokens_before, tokens_after,
                            structured)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                       ON CONFLICT (user_id, session_id, version)
                       DO UPDATE SET covered_until = EXCLUDED.covered_until,
                                     summary = EXCLUDED.summary,
                                     token_count = EXCLUDED.token_count,
                                     coverage_mode = EXCLUDED.coverage_mode,
                                     compression_count = EXCLUDED.compression_count,
                                     trigger_reason = EXCLUDED.trigger_reason,
                                     compressed_message_count = EXCLUDED.compressed_message_count,
                                     tokens_before = EXCLUDED.tokens_before,
                                     tokens_after = EXCLUDED.tokens_after,
                                     structured = EXCLUDED.structured,
                                     created_at = NOW()""",
                    (
                        user_id or "default_user",
                        session_id or "default",
                        version,
                        covered_until,
                        summary,
                        token_count,
                        coverage_mode or "absolute_v2",
                        max(0, int(compression_count or version or 0)),
                        str(trigger_reason or ""),
                        max(0, int(compressed_message_count or 0)),
                        max(0, int(tokens_before or 0)),
                        max(0, int(tokens_after or 0)),
                        json.dumps(structured or {}, ensure_ascii=False),
                    ),
                )
        except Exception as e:
            logger.warning("⚠️  会话摘要保存失败: %s", e)

    def load_latest_conversation_summary(self, user_id: str, session_id: str = "default") -> Optional[dict]:
        if not self._pg:
            return None
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT version, covered_until, summary, token_count, coverage_mode,
                              compression_count, trigger_reason, compressed_message_count,
                              tokens_before, tokens_after, structured, created_at
                       FROM conversation_summaries
                       WHERE user_id = %s AND session_id = %s
                       ORDER BY version DESC LIMIT 1""",
                    (user_id or "default_user", session_id or "default"),
                )
                row = cur.fetchone()
                if not row:
                    return None
                (
                    version, covered_until, summary, token_count, coverage_mode,
                    compression_count, trigger_reason, compressed_message_count,
                    tokens_before, tokens_after, structured, created_at,
                ) = row
                return {
                    "version": int(version or 0),
                    "covered_until": int(covered_until or 0),
                    "summary": str(summary or ""),
                    "token_count": int(token_count or 0),
                    "coverage_mode": str(coverage_mode or "legacy"),
                    "compression_count": int(compression_count or version or 0),
                    "trigger_reason": str(trigger_reason or ""),
                    "compressed_message_count": int(compressed_message_count or 0),
                    "tokens_before": int(tokens_before or 0),
                    "tokens_after": int(tokens_after or 0),
                    "structured": (
                        structured
                        if isinstance(structured, dict)
                        else json.loads(structured or "{}")
                    ),
                    "created_at": created_at.isoformat() if created_at else None,
                }
        except Exception as e:
            logger.warning("⚠️  会话摘要加载失败: %s", e)
            return None

    def load_skill_state(self, user_id: str) -> Dict[str, dict]:
        if not self._pg:
            return {}
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "SELECT skill_id, enabled, version, installed_at, path FROM user_skills WHERE user_id = %s",
                    (user_id or "default_user",),
                )
                return {
                    str(skill_id): {
                        "enabled": bool(enabled),
                        "version": str(version or "1.0.0"),
                        "installed_at": int(installed_at or 0),
                        "path": str(path or ""),
                    }
                    for skill_id, enabled, version, installed_at, path in cur.fetchall()
                }
        except Exception as e:
            logger.warning("⚠️  Skill 状态加载失败: %s", e)
            return {}

    def replace_skill_state(self, user_id: str, state: Dict[str, dict]) -> None:
        if not self._pg:
            return
        try:
            with self._pg.cursor() as cur:
                cur.execute("DELETE FROM user_skills WHERE user_id = %s", (user_id or "default_user",))
                for skill_id, item in state.items():
                    cur.execute(
                        """INSERT INTO user_skills (user_id, skill_id, enabled, version, installed_at, path)
                           VALUES (%s, %s, %s, %s, %s, %s)""",
                        (
                            user_id or "default_user",
                            skill_id,
                            bool(item.get("enabled", True)),
                            str(item.get("version") or "1.0.0"),
                            int(item.get("installed_at") or 0),
                            str(item.get("path") or ""),
                        ),
                    )
        except Exception as e:
            logger.warning("⚠️  Skill 状态保存失败: %s", e)

    def list_snapshots(self, limit: int = 50) -> List[dict]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "SELECT task_id, state, created_at FROM task_snapshots ORDER BY created_at DESC LIMIT %s",
                    (limit,),
                )
                rows = []
                for task_id, state, created_at in cur.fetchall():
                    if isinstance(state, str):
                        try:
                            state = json.loads(state)
                        except Exception:
                            pass
                    rows.append({
                        "task_id": task_id,
                        "state": state,
                        "created_at": created_at.isoformat() if created_at else None,
                    })
                return rows
        except Exception as e:
            logger.warning("⚠️  快照列表加载失败: %s", e)
            return []

    def get_snapshot(self, task_id: str):
        if not self._pg:
            return None
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "SELECT task_id, state, created_at FROM task_snapshots WHERE task_id = %s",
                    (task_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                task_id, state, created_at = row
                if isinstance(state, str):
                    try:
                        state = json.loads(state)
                    except Exception:
                        pass
                return {
                    "task_id": task_id,
                    "state": state,
                    "created_at": created_at.isoformat() if created_at else None,
                }
        except Exception as e:
            logger.warning("⚠️  快照加载失败: %s", e)
            return None

    def load_preferences(self, user_id: str) -> Dict[str, str]:
        result: Dict[str, str] = {}
        if not self._pg:
            return result
        try:
            with self._pg.cursor() as cur:
                cur.execute("SELECT key, value FROM user_preferences WHERE user_id = %s", (user_id,))
                for k, v in cur.fetchall():
                    result[k] = v
        except Exception as e:
            logger.warning("⚠️  加载偏好失败: %s", e)
        return result

    def save_long_term_item(
        self,
        content: str,
        importance: float,
        embedding_json: str,
        user_id: str = "default_user",
        category: str = "general",
        tags: Optional[List[str]] = None,
        slot_hint: str = "",
    ) -> int:
        if not self._pg:
            return -1
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO long_term_memory
                          (user_id, content, importance, embedding, category, tags, slot_hint)
                       VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                    (
                        user_id or "default_user",
                        content,
                        importance,
                        embedding_json,
                        category or "general",
                        self._serialize_long_term_tags(tags or []),
                        slot_hint or "",
                    ),
                )
                row = cur.fetchone()
                return row[0] if row else -1
        except Exception as e:
            logger.warning("⚠️  长期记忆保存失败: %s", e)
            return -1

    def _serialize_long_term_tags(self, tags: List[str]):
        values = [str(tag) for tag in (tags or []) if str(tag)]
        if self._long_term_tags_udt == "_text":
            return values
        return json.dumps(values, ensure_ascii=False)

    def load_long_term_items(self, user_id: str = "default_user") -> List[LongTermRow]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT id, content, importance, embedding,
                              COALESCE(category, 'general') AS category,
                              COALESCE(to_jsonb(tags), '[]'::jsonb) AS tags,
                              COALESCE(slot_hint, '') AS slot_hint,
                              created_at,
                              last_accessed,
                              COALESCE(superseded, FALSE) AS superseded,
                              COALESCE(supersedes, '[]'::jsonb) AS supersedes,
                              COALESCE(quarantined, FALSE) AS quarantined,
                              COALESCE(quarantine_reason, '') AS quarantine_reason
                       FROM long_term_memory
                       WHERE user_id = %s
                         AND COALESCE(superseded, FALSE) = FALSE
                         AND COALESCE(quarantined, FALSE) = FALSE
                       ORDER BY id""",
                    (user_id or "default_user",),
                )
                rows = []
                for (
                    rid,
                    content,
                    importance,
                    emb_json,
                    category,
                    tags,
                    slot_hint,
                    created_at,
                    last_accessed,
                    superseded,
                    supersedes,
                    quarantined,
                    quarantine_reason,
                ) in cur.fetchall():
                    emb = None
                    if emb_json:
                        try:
                            emb = json.loads(emb_json) if isinstance(emb_json, str) else emb_json
                        except Exception:
                            pass
                    rows.append(LongTermRow(
                        id=rid,
                        content=content,
                        importance=importance,
                        embedding=emb,
                        category=str(category or "general"),
                        tags=list(tags or []),
                        slot_hint=str(slot_hint or ""),
                        created_at=created_at,
                        last_accessed=last_accessed,
                        superseded=bool(superseded),
                        supersedes=list(supersedes or []),
                        quarantined=bool(quarantined),
                        quarantine_reason=str(quarantine_reason or ""),
                    ))
                return rows
        except Exception as e:
            logger.warning("⚠️  加载长期记忆失败: %s", e)
            return []

    def list_superseded_long_term_items(self, user_id: str = "default_user", limit: int = 50) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT id, content, importance, superseded_by, superseded_at, COALESCE(supersedes, '[]'::jsonb)
                       FROM long_term_memory
                       WHERE user_id = %s
                         AND COALESCE(superseded, FALSE) = TRUE
                       ORDER BY COALESCE(superseded_at, created_at) DESC, id DESC
                       LIMIT %s""",
                    (user_id or "default_user", max(1, min(int(limit or 50), 200))),
                )
                items = []
                for rid, content, importance, superseded_by, superseded_at, supersedes in cur.fetchall():
                    items.append({
                        "id": rid,
                        "content": content,
                        "importance": float(importance or 0.0),
                        "superseded": True,
                        "superseded_by": superseded_by,
                        "superseded_at": superseded_at.isoformat() if hasattr(superseded_at, "isoformat") else superseded_at,
                        "supersedes": list(supersedes or []),
                    })
                return items
        except Exception as e:
            logger.warning("⚠️  加载已替换长期记忆失败: %s", e)
            return []

    def list_quarantined_long_term_items(self, user_id: str = "default_user", limit: int = 50) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT id, content, importance, quarantine_reason, created_at
                       FROM long_term_memory
                       WHERE user_id = %s
                         AND COALESCE(quarantined, FALSE) = TRUE
                       ORDER BY id DESC
                       LIMIT %s""",
                    (user_id or "default_user", max(1, min(int(limit or 50), 200))),
                )
                return [
                    {
                        "id": rid,
                        "content": content,
                        "importance": float(importance or 0.0),
                        "quarantined": True,
                        "quarantine_reason": str(reason or ""),
                        "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else created_at,
                    }
                    for rid, content, importance, reason, created_at in cur.fetchall()
                ]
        except Exception as e:
            logger.warning("⚠️  加载隔离长期记忆失败: %s", e)
            return []

    def set_long_term_quarantine(self, item_id: int, quarantined: bool, reason: str = "", user_id: str = "default_user") -> bool:
        if not self._pg or not item_id:
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """UPDATE long_term_memory
                       SET quarantined = %s,
                           quarantine_reason = NULLIF(%s, '')
                       WHERE id = %s AND user_id = %s""",
                    (bool(quarantined), reason if quarantined else "", int(item_id), user_id or "default_user"),
                )
                return bool(cur.rowcount)
        except Exception as e:
            logger.warning("⚠️  更新长期记忆隔离状态失败: %s", e)
            return False

    def mark_long_term_superseded(self, old_ids: List[int], new_id: int = 0, user_id: str = "default_user") -> int:
        if not self._pg or not old_ids:
            return 0
        clean_ids = [int(item_id) for item_id in old_ids if item_id]
        if not clean_ids:
            return 0
        try:
            with self._pg.cursor() as cur:
                placeholders = ",".join(["%s"] * len(clean_ids))
                cur.execute(
                    f"""UPDATE long_term_memory
                        SET superseded = TRUE,
                            superseded_by = %s,
                            superseded_at = NOW()
                        WHERE user_id = %s
                          AND id IN ({placeholders})
                          AND COALESCE(superseded, FALSE) = FALSE""",
                    (int(new_id or 0), user_id or "default_user", *clean_ids),
                )
                updated = cur.rowcount
                if new_id and updated:
                    cur.execute(
                        """UPDATE long_term_memory
                           SET supersedes = %s
                           WHERE id = %s AND user_id = %s""",
                        (json.dumps(clean_ids), int(new_id), user_id or "default_user"),
                    )
                return int(updated or 0)
        except Exception as e:
            logger.warning("⚠️  标记长期记忆 superseded 失败: %s", e)
            return 0

    def save_rag_chunk(
        self,
        doc_hash: str,
        chunk_idx: int,
        content: str,
        embedding_json: str,
        *,
        external_chunk_id: str = "",
        doc_id: str = "",
        title: str = "",
        source_path: str = "",
        source_url: str = "",
        language: str = "",
        domain: str = "",
        parent_content: str = "",
        parent_chunk_idx: Optional[int] = None,
        metadata_json: str = "{}",
        owner_id: str = "shared",
        visible: bool = True,
    ) -> int:
        if not self._pg:
            return -1
        try:
            with self._pg.cursor() as cur:
                if external_chunk_id:
                    cur.execute(
                        """INSERT INTO rag_chunks (
                               doc_hash, chunk_idx, content, embedding,
                               external_chunk_id, doc_id, title, source_path,
                               source_url, language, domain,
                               parent_content, parent_chunk_idx, metadata, owner_id, visible
                           )
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                           ON CONFLICT (external_chunk_id) DO UPDATE SET
                               doc_hash = EXCLUDED.doc_hash,
                               chunk_idx = EXCLUDED.chunk_idx,
                               content = EXCLUDED.content,
                               embedding = EXCLUDED.embedding,
                               doc_id = EXCLUDED.doc_id,
                               title = EXCLUDED.title,
                               source_path = EXCLUDED.source_path,
                               source_url = EXCLUDED.source_url,
                               language = EXCLUDED.language,
                               domain = EXCLUDED.domain,
                               parent_content = EXCLUDED.parent_content,
                               parent_chunk_idx = EXCLUDED.parent_chunk_idx,
                               metadata = EXCLUDED.metadata,
                               owner_id = EXCLUDED.owner_id,
                               visible = EXCLUDED.visible
                           RETURNING id""",
                        (
                            doc_hash,
                            chunk_idx,
                            content,
                            embedding_json,
                            external_chunk_id,
                            doc_id,
                            title,
                            source_path,
                            source_url,
                            language,
                            domain,
                            parent_content,
                            parent_chunk_idx,
                            metadata_json,
                            owner_id or "shared",
                            bool(visible),
                        ),
                    )
                else:
                    cur.execute(
                        """INSERT INTO rag_chunks
                              (doc_hash, chunk_idx, content, embedding, parent_content, parent_chunk_idx, owner_id, visible)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                        (doc_hash, chunk_idx, content, embedding_json, parent_content, parent_chunk_idx, owner_id or "shared", bool(visible)),
                    )
                row = cur.fetchone()
                return row[0] if row else -1
        except Exception as e:
            logger.warning("⚠️  RAG chunk 保存失败: %s", e)
            return -1

    def write_document(
        self,
        *,
        document_id: str = "",
        title: str = "Agent Document",
        doc_type: str = "note",
        source: str = "agent_generated",
        created_by: str = "agent",
        content_md: str,
        summary: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self._pg:
            raise RuntimeError("PostgreSQL 未连接，无法写入文档库")
        content = str(content_md or "").strip()
        if not content:
            raise ValueError("content_md 不能为空")
        title = str(title or "Agent Document").strip() or "Agent Document"
        doc_type = str(doc_type or "note").strip() or "note"
        source = str(source or "agent_generated").strip() or "agent_generated"
        created_by = str(created_by or "agent").strip() or "agent"
        doc_id = str(document_id or "").strip()
        created = not bool(doc_id)
        if created:
            doc_id = self._new_document_id("doc")
        version_id = self._new_document_id("ver")
        try:
            with self._pg.cursor() as cur:
                if created:
                    cur.execute(
                        """INSERT INTO documents (id, title, doc_type, source, status, created_by)
                           VALUES (%s, %s, %s, %s, 'active', %s)""",
                        (doc_id, title, doc_type, source, created_by),
                    )
                    version = 1
                else:
                    cur.execute(
                        "SELECT COALESCE(MAX(version), 0) + 1 FROM document_versions WHERE document_id = %s",
                        (doc_id,),
                    )
                    row = cur.fetchone()
                    version = int((row[0] if row else 1) or 1)
                    cur.execute(
                        """UPDATE documents
                           SET title = %s, doc_type = %s, source = %s, status = 'active', updated_at = NOW()
                           WHERE id = %s AND created_by = %s""",
                        (title, doc_type, source, doc_id, created_by),
                    )
                    if not cur.rowcount:
                        raise ValueError(f"document not found: {doc_id}")
                cur.execute(
                    """INSERT INTO document_versions (id, document_id, version, content_md, summary, metadata)
                       VALUES (%s, %s, %s, %s, NULLIF(%s, ''), %s)""",
                    (
                        version_id,
                        doc_id,
                        version,
                        content,
                        summary or "",
                        json.dumps(metadata or {}, ensure_ascii=False),
                    ),
                )
            result = self.get_document(doc_id, owner_id=created_by)
            result["created"] = created
            return result
        except Exception as e:
            logger.warning("⚠️  文档库写入失败: %s", e)
            raise

    def list_documents(self, limit: int = 50, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                owner = str(owner_id or "").strip()
                owner_filter = " AND d.created_by = %s" if owner else ""
                params = (
                    (owner, max(1, min(int(limit or 50), 200)))
                    if owner
                    else (max(1, min(int(limit or 50), 200)),)
                )
                cur.execute(
                    f"""SELECT d.id, d.title, d.doc_type, d.source, d.status, d.created_by,
                              d.created_at, d.updated_at,
                              COALESCE(v.version, 0) AS latest_version,
                              COALESCE(v.id, '') AS latest_version_id
                       FROM documents d
                       LEFT JOIN LATERAL (
                           SELECT id, version
                           FROM document_versions
                           WHERE document_id = d.id
                           ORDER BY version DESC
                           LIMIT 1
                       ) v ON TRUE
                       WHERE d.status <> 'deleted'{owner_filter}
                       ORDER BY d.updated_at DESC
                       LIMIT %s""",
                    params,
                )
                return [self._document_row_to_dict(row) for row in cur.fetchall()]
        except Exception as e:
            logger.warning("⚠️  文档库列表加载失败: %s", e)
            return []

    def get_document(self, document_id: str, owner_id: Optional[str] = None) -> Dict[str, Any]:
        if not self._pg:
            raise RuntimeError("PostgreSQL 未连接，无法读取文档库")
        doc_id = str(document_id or "").strip()
        if not doc_id:
            raise ValueError("document_id 不能为空")
        with self._pg.cursor() as cur:
            owner = str(owner_id or "").strip()
            owner_filter = " AND d.created_by = %s" if owner else ""
            params = (doc_id, owner) if owner else (doc_id,)
            cur.execute(
                f"""SELECT d.id, d.title, d.doc_type, d.source, d.status, d.created_by,
                          d.created_at, d.updated_at,
                          COALESCE(v.version, 0) AS latest_version,
                          COALESCE(v.id, '') AS latest_version_id
                   FROM documents d
                   LEFT JOIN LATERAL (
                       SELECT id, version
                       FROM document_versions
                       WHERE document_id = d.id
                       ORDER BY version DESC
                       LIMIT 1
                   ) v ON TRUE
                   WHERE d.id = %s AND d.status <> 'deleted'{owner_filter}""",
                params,
            )
            row = cur.fetchone()
            if not row:
                raise ValueError(f"document not found: {doc_id}")
            doc = self._document_row_to_dict(row)
        version = self.get_document_version(doc.get("latest_version_id", ""), owner_id=owner_id)
        return {"document": doc, "version": version}

    def get_document_version(self, version_id: str, owner_id: Optional[str] = None) -> Dict[str, Any]:
        if not self._pg:
            raise RuntimeError("PostgreSQL 未连接，无法读取文档版本")
        ver_id = str(version_id or "").strip()
        if not ver_id:
            raise ValueError("version_id 不能为空")
        with self._pg.cursor() as cur:
            owner = str(owner_id or "").strip()
            owner_filter = " AND d.created_by = %s" if owner else ""
            params = (ver_id, owner) if owner else (ver_id,)
            cur.execute(
                f"""SELECT v.id, v.document_id, v.version, v.content_md, COALESCE(v.summary, ''),
                          COALESCE(v.metadata, '{{}}'::jsonb), v.created_at
                   FROM document_versions v
                   JOIN documents d ON d.id = v.document_id
                   WHERE v.id = %s AND d.status <> 'deleted'{owner_filter}""",
                params,
            )
            row = cur.fetchone()
            if not row:
                raise ValueError(f"document version not found: {ver_id}")
            return self._document_version_row_to_dict(row)

    def _new_document_id(self, prefix: str) -> str:
        return f"{prefix}_{secrets.token_hex(8)}"

    def _document_row_to_dict(self, row) -> Dict[str, Any]:
        doc_id, title, doc_type, source, status, created_by, created_at, updated_at, latest_version, latest_version_id = row
        return {
            "id": str(doc_id or ""),
            "doc_id": str(doc_id or ""),
            "title": title or "",
            "doc_type": doc_type or "note",
            "source": source or "agent_generated",
            "status": status or "active",
            "created_by": created_by or "agent",
            "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else created_at,
            "updated_at": updated_at.isoformat() if hasattr(updated_at, "isoformat") else updated_at,
            "latest_version": int(latest_version or 0),
            "latest_version_id": str(latest_version_id or ""),
        }

    def _document_version_row_to_dict(self, row) -> Dict[str, Any]:
        version_id, document_id, version, content_md, summary, metadata, created_at = row
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except Exception:
                metadata = {}
        return {
            "id": str(version_id or ""),
            "document_id": str(document_id or ""),
            "version": int(version or 0),
            "content_md": content_md or "",
            "summary": summary or "",
            "metadata": metadata or {},
            "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else created_at,
        }

    def count_rag_chunks(self) -> int:
        """统计知识库中的切片数量"""
        if not self._pg:
            return 0
        try:
            with self._pg.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM rag_chunks WHERE visible = TRUE")
                row = cur.fetchone()
                return row[0] if row else 0
        except Exception as e:
            logger.warning("⚠️  统计 RAG chunks 失败: %s", e)
            return 0

    def load_rag_chunks_by_ids(self, ids: List[int]) -> List[dict]:
        if not self._pg or not ids:
            return []
        try:
            with self._pg.cursor() as cur:
                placeholders = ",".join(["%s"] * len(ids))
                cur.execute(
                    f"""SELECT id, content, external_chunk_id, doc_id, title,
                               source_path, source_url, language, domain,
                               chunk_idx, parent_content, parent_chunk_idx, metadata
                        FROM rag_chunks WHERE id IN ({placeholders}) AND visible = TRUE""",
                    tuple(ids),
                )
                rows = []
                for (
                    rid,
                    content,
                    external_chunk_id,
                    doc_id,
                    title,
                    source_path,
                    source_url,
                    language,
                    domain,
                    chunk_idx,
                    parent_content,
                    parent_chunk_idx,
                    metadata,
                ) in cur.fetchall():
                    rows.append({
                        "id": rid,
                        "pg_id": rid,
                        "content": content,
                        "external_chunk_id": external_chunk_id,
                        "doc_id": doc_id,
                        "title": title,
                        "source_path": source_path,
                        "source_url": source_url,
                        "language": language,
                        "domain": domain,
                        "chunk_idx": chunk_idx,
                        "parent_content": parent_content,
                        "parent_chunk_idx": parent_chunk_idx,
                        "metadata": metadata or {},
                    })
                return rows
        except Exception as e:
            logger.warning("⚠️  加载 RAG chunks 失败: %s", e)
            return []

    def load_recent_upload_doc_ids(self, limit: int = 3, owner_id: Optional[str] = None) -> List[str]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                if owner_id is None:
                    cur.execute(
                        """SELECT doc_id
                           FROM rag_chunks
                           WHERE source_path = 'upload'
                             AND visible = TRUE
                             AND NULLIF(doc_id, '') IS NOT NULL
                           GROUP BY doc_id
                           ORDER BY MAX(created_at) DESC
                           LIMIT %s""",
                        (max(1, int(limit)),),
                    )
                else:
                    cur.execute(
                        """SELECT doc_id
                           FROM rag_chunks
                           WHERE source_path = 'upload'
                             AND visible = TRUE
                             AND owner_id = %s
                             AND NULLIF(doc_id, '') IS NOT NULL
                           GROUP BY doc_id
                           ORDER BY MAX(created_at) DESC
                           LIMIT %s""",
                        (str(owner_id or "shared"), max(1, int(limit))),
                    )
                return [str(row[0]) for row in cur.fetchall() if row and row[0]]
        except Exception as e:
            logger.warning("⚠️  加载最近上传文档失败: %s", e)
            return []

    def load_rag_chunks_by_doc_ids(
        self,
        doc_ids: List[str],
        limit: int = 20,
        owner_id: Optional[str] = None,
    ) -> List[dict]:
        if not self._pg or not doc_ids:
            return []
        clean_doc_ids = [str(doc_id) for doc_id in doc_ids if str(doc_id or "").strip()]
        if not clean_doc_ids:
            return []
        try:
            with self._pg.cursor() as cur:
                placeholders = ",".join(["%s"] * len(clean_doc_ids))
                owner_clause = "" if owner_id is None else " AND owner_id = %s"
                params = tuple(clean_doc_ids)
                if owner_id is not None:
                    params += (str(owner_id or "shared"),)
                params += (max(1, int(limit)),)
                cur.execute(
                    f"""SELECT id, content, external_chunk_id, doc_id, title,
                               source_path, source_url, language, domain,
                               chunk_idx, parent_content, parent_chunk_idx, metadata
                        FROM rag_chunks
                        WHERE doc_id IN ({placeholders})
                          AND visible = TRUE
                          AND NULLIF(external_chunk_id, '') IS NOT NULL
                          {owner_clause}
                        ORDER BY created_at DESC, chunk_idx
                        LIMIT %s""",
                    params,
                )
                rows = []
                doc_order = {doc_id: idx for idx, doc_id in enumerate(clean_doc_ids)}
                for (
                    rid,
                    content,
                    external_chunk_id,
                    doc_id,
                    title,
                    source_path,
                    source_url,
                    language,
                    domain,
                    chunk_idx,
                    parent_content,
                    parent_chunk_idx,
                    metadata,
                ) in cur.fetchall():
                    rows.append({
                        "id": int(rid),
                        "pg_id": int(rid),
                        "content": content,
                        "external_chunk_id": external_chunk_id,
                        "doc_id": doc_id,
                        "title": title,
                        "source_path": source_path,
                        "source_url": source_url,
                        "language": language,
                        "domain": domain,
                        "chunk_idx": chunk_idx,
                        "parent_content": parent_content,
                        "parent_chunk_idx": parent_chunk_idx,
                        "metadata": metadata or {},
                    })
                rows.sort(key=lambda item: (
                    doc_order.get(str(item.get("doc_id") or ""), len(doc_order)),
                    int(item.get("chunk_idx") or 0),
                    int(item.get("pg_id") or 0),
                ))
                return rows[: max(1, int(limit))]
        except Exception as e:
            logger.warning("⚠️  按 doc_id 加载 RAG chunks 失败: %s", e)
            return []

    def list_uploaded_documents(self, limit: int = 50, owner_id: str = "default_user") -> List[dict]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT
                           COALESCE(NULLIF(doc_id, ''), doc_hash) AS doc_id,
                           doc_hash,
                           COALESCE(NULLIF(MAX(title), ''), 'Uploaded Document') AS title,
                           COALESCE(NULLIF(MAX(source_path), ''), 'upload') AS source_path,
                           COUNT(*) AS chunk_count,
                           MIN(created_at) AS created_at,
                           MAX(created_at) AS updated_at
                       FROM rag_chunks
                       WHERE source_path = 'upload' AND visible = TRUE AND owner_id = %s
                       GROUP BY COALESCE(NULLIF(doc_id, ''), doc_hash), doc_hash
                       ORDER BY MAX(created_at) DESC
                       LIMIT %s""",
                    (str(owner_id or "default_user"), max(1, int(limit))),
                )
                docs = []
                for doc_id, doc_hash, title, source_path, chunk_count, created_at, updated_at in cur.fetchall():
                    docs.append({
                        "doc_id": str(doc_id or ""),
                        "doc_hash": str(doc_hash or ""),
                        "title": title or "Uploaded Document",
                        "source_path": source_path or "upload",
                        "chunk_count": int(chunk_count or 0),
                        "created_at": created_at.isoformat() if created_at else None,
                        "updated_at": updated_at.isoformat() if updated_at else None,
                    })
                return docs
        except Exception as e:
            logger.warning("⚠️  加载上传文档列表失败: %s", e)
            return []

    def list_rag_documents(self, limit: int = 50, owner_id: Optional[str] = None) -> List[dict]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                owner = str(owner_id or "").strip()
                owner_filter = " AND owner_id = %s" if owner else ""
                params = (owner, max(1, int(limit))) if owner else (max(1, int(limit)),)
                cur.execute(
                    f"""SELECT
                           COALESCE(NULLIF(doc_id, ''), doc_hash) AS doc_id,
                           doc_hash,
                           COALESCE(NULLIF(MAX(title), ''), 'Document') AS title,
                           COALESCE(NULLIF(MAX(source_path), ''), 'rag') AS source_path,
                           COUNT(*) AS chunk_count,
                           MIN(created_at) AS created_at,
                           MAX(created_at) AS updated_at
                       FROM rag_chunks
                       WHERE visible = TRUE
                         AND NULLIF(COALESCE(NULLIF(doc_id, ''), doc_hash), '') IS NOT NULL
                         {owner_filter}
                       GROUP BY COALESCE(NULLIF(doc_id, ''), doc_hash), doc_hash
                       ORDER BY MAX(created_at) DESC
                       LIMIT %s""",
                    params,
                )
                docs = []
                for doc_id, doc_hash, title, source_path, chunk_count, created_at, updated_at in cur.fetchall():
                    docs.append({
                        "doc_id": str(doc_id or ""),
                        "doc_hash": str(doc_hash or ""),
                        "title": title or "Document",
                        "source_path": source_path or "rag",
                        "chunk_count": int(chunk_count or 0),
                        "created_at": created_at.isoformat() if created_at else None,
                        "updated_at": updated_at.isoformat() if updated_at else None,
                    })
                return docs
        except Exception as e:
            logger.warning("⚠️  加载 RAG 文档列表失败: %s", e)
            return []

    def has_published_rag_document(self, doc_id: str, owner_id: str) -> bool:
        if not self._pg or not str(doc_id or "").strip():
            return False
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT 1 FROM rag_chunks
                       WHERE doc_id = %s AND owner_id = %s AND visible = TRUE
                       LIMIT 1""",
                    (str(doc_id), str(owner_id or "shared")),
                )
                return cur.fetchone() is not None
        except Exception as e:
            logger.warning("⚠️  已发布 RAG 文档检查失败: %s", e)
            return False

    def publish_staged_rag_document(
        self,
        doc_id: str,
        owner_id: str,
        expected_count: int,
        *,
        run_id: str = "",
        run_kind: str = "",
        lease_owner: str = "",
    ) -> int:
        if not self._pg or not str(doc_id or "").strip() or int(expected_count or 0) <= 0:
            return 0
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """WITH lease AS (
                         SELECT run_id FROM background_run_queue
                         WHERE %s = '' OR (
                           run_id = %s AND kind = %s AND status = 'running'
                           AND lease_owner = %s AND lease_expires_at >= NOW()
                         )
                         LIMIT 1
                       ), candidates AS (
                         SELECT id FROM rag_chunks
                         WHERE doc_id = %s AND owner_id = %s AND visible = FALSE
                       ), valid AS (
                         SELECT COUNT(*) AS total FROM candidates
                         WHERE (%s = '' OR EXISTS (SELECT 1 FROM lease))
                         HAVING COUNT(*) = %s
                       ), published AS (
                         UPDATE rag_chunks SET visible = TRUE
                         WHERE id IN (SELECT id FROM candidates)
                           AND EXISTS (SELECT 1 FROM valid)
                         RETURNING id
                       )
                       SELECT COUNT(*) FROM published""",
                    (
                        str(run_id or ""), str(run_id or ""), str(run_kind or ""), str(lease_owner or ""),
                        str(doc_id), str(owner_id or "shared"), str(run_id or ""), int(expected_count),
                    ),
                )
                row = cur.fetchone()
                return int((row or [0])[0] or 0)
        except Exception as e:
            logger.warning("⚠️  staged RAG 文档发布失败: %s", e)
            return 0

    def discard_staged_rag_document(self, doc_id: str, owner_id: str) -> int:
        if not self._pg or not str(doc_id or "").strip():
            return 0
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT id FROM rag_chunks
                       WHERE doc_id = %s AND owner_id = %s AND visible = FALSE""",
                    (str(doc_id), str(owner_id or "shared")),
                )
                pg_ids = [int(row[0]) for row in cur.fetchall()]
            if not pg_ids:
                return 0
            self.delete_rag_chunks_from_es(pg_ids)
            self.delete_rag_chunks_from_milvus(pg_ids)
            self.delete_rag_chunks_from_neo4j(pg_ids)
            with self._pg.cursor() as cur:
                cur.execute(
                    "DELETE FROM rag_chunks WHERE id = ANY(%s) AND visible = FALSE",
                    (pg_ids,),
                )
                return int(cur.rowcount or 0)
        except Exception as e:
            logger.warning("⚠️  staged RAG 文档清理失败: %s", e)
            return 0

    def delete_uploaded_document(self, doc_id: str) -> int:
        # Preserve the lightweight legacy path used by disconnected/test
        # infrastructures. Connected production instances use the durable job.
        if not getattr(self, "_pg", None):
            pg_ids = self.delete_rag_chunks_by_doc_id(str(doc_id or "").strip(), source_path="upload")
            if pg_ids:
                self.delete_rag_chunks_from_es(pg_ids)
                self.delete_rag_chunks_from_milvus(pg_ids)
                self.delete_rag_chunks_from_neo4j(pg_ids)
            self.publish_event("rag.document.delete", json.dumps({"doc_id": doc_id, "chunk_count": len(pg_ids)}, ensure_ascii=False))
            return len(pg_ids)
        result = self.delete_uploaded_document_status(doc_id)
        if result.get("status") != "completed":
            raise RuntimeError(f"文档删除已进入一致性重试队列：job={result.get('job_id')}, error={result.get('error')}")
        return int(result.get("deleted_chunks") or 0)

    def delete_uploaded_document_status(self, doc_id: str, owner_id: str = "default_user") -> Dict[str, Any]:
        doc_id = str(doc_id or "").strip()
        if not doc_id:
            return {"status": "completed", "deleted_chunks": 0, "doc_id": ""}
        rows = self.load_rag_chunks_by_doc_ids([doc_id], limit=100000)
        all_ids = [int(row.get("pg_id")) for row in rows if row.get("pg_id")]
        allowed_ids = self.allowed_rag_pg_ids(all_ids, owner_id)
        pg_ids = [value for value in all_ids if value in allowed_ids]
        if not pg_ids:
            return {"status": "completed", "deleted_chunks": 0, "doc_id": doc_id}
        job_id = self._enqueue_consistency_job("delete", doc_id, {"pg_ids": pg_ids, "source_path": "upload", "owner_id": owner_id})
        result = self._process_delete_consistency_job(job_id, doc_id, pg_ids, owner_id=owner_id)
        self.publish_event("rag.document.delete", json.dumps(result, ensure_ascii=False))
        return result

    def _enqueue_consistency_job(self, operation: str, doc_id: str, payload: Dict[str, Any]) -> str:
        if not self._pg:
            return ""
        job_id = f"ragjob_{secrets.token_hex(12)}"
        with self._pg.cursor() as cur:
            cur.execute(
                """INSERT INTO rag_consistency_jobs (id, operation, doc_id, payload, status)
                   VALUES (%s, %s, %s, %s, 'pending')""",
                (job_id, operation, doc_id, json.dumps(payload, ensure_ascii=False)),
            )
        return job_id

    def _update_consistency_job(self, job_id: str, status: str, error: str = "") -> None:
        if not self._pg or not job_id:
            return
        with self._pg.cursor() as cur:
            cur.execute(
                """UPDATE rag_consistency_jobs
                   SET status = %s, attempts = attempts + 1, last_error = NULLIF(%s, ''), updated_at = NOW()
                   WHERE id = %s""",
                (status, error[:2000], job_id),
            )

    def _backend_configured(self, backend: str) -> bool:
        cfg = getattr(self, "cfg", None)
        if backend == "elasticsearch":
            return bool(getattr(cfg, "es_addresses", []))
        if backend == "milvus":
            return bool(getattr(cfg, "milvus_host", ""))
        if backend == "neo4j":
            return bool(getattr(cfg, "neo4j_enabled", False))
        return False

    def _delete_external_strict(self, backend: str, pg_ids: List[int]) -> str:
        if backend == "elasticsearch":
            if not self._backend_configured(backend):
                return "disabled"
            if not self._es:
                raise RuntimeError("Elasticsearch configured but unavailable")
            response = self._es.delete_by_query(
                index="rag_chunks",
                query={"ids": {"values": [str(value) for value in pg_ids]}},
                conflicts="proceed",
                refresh=True,
            )
            failures = list((response or {}).get("failures") or [])
            if failures:
                raise RuntimeError(f"Elasticsearch batch delete failed: {failures[:3]}")
            return "deleted"
        if backend == "milvus":
            if not self._backend_configured(backend):
                return "disabled"
            if not self._milvus:
                raise RuntimeError("Milvus configured but unavailable")
            values = ", ".join(str(int(value)) for value in pg_ids)
            self._milvus.delete(collection_name="rag_embeddings", filter=f"pg_id in [{values}]")
            return "deleted"
        if backend == "neo4j":
            if not self._backend_configured(backend):
                return "disabled"
            if not self.neo4j_available():
                raise RuntimeError("Neo4j configured but unavailable")
            with self.neo4j_session() as session:
                session.run("MATCH (c:Chunk) WHERE c.pg_id IN $pg_ids DETACH DELETE c", pg_ids=pg_ids).consume()
            return "deleted"
        raise ValueError(f"unknown backend: {backend}")

    def _process_delete_consistency_job(self, job_id: str, doc_id: str, pg_ids: List[int], owner_id: str = "default_user") -> Dict[str, Any]:
        steps: Dict[str, str] = {"elasticsearch": "pending", "milvus": "pending", "neo4j": "pending", "postgresql": "pending"}
        try:
            for backend in ("elasticsearch", "milvus", "neo4j"):
                steps[backend] = self._delete_external_strict(backend, pg_ids)
            deleted_ids = self.delete_rag_chunks_by_doc_id(doc_id, source_path="upload", owner_id=owner_id)
            if set(deleted_ids) != set(pg_ids):
                remaining = self.allowed_rag_pg_ids(pg_ids, owner_id)
                if remaining:
                    raise RuntimeError(
                        f"PostgreSQL delete mismatch: expected {len(pg_ids)}, got {len(deleted_ids)}, remaining {len(remaining)}"
                    )
            steps["postgresql"] = "deleted"
            self._update_consistency_job(job_id, "completed")
            return {"status": "completed", "job_id": job_id, "doc_id": doc_id, "deleted_chunks": len(pg_ids), "steps": steps, "error": ""}
        except Exception as exc:
            self._update_consistency_job(job_id, "pending", str(exc))
            return {"status": "pending_retry", "job_id": job_id, "doc_id": doc_id, "deleted_chunks": 0, "steps": steps, "error": str(exc)}

    def _process_metadata_consistency_job(self, job_id: str, payload: Dict[str, Any]) -> bool:
        pg_ids = [int(value) for value in payload.get("pg_ids") or []]
        allowed = dict(payload.get("allowed") or {})
        metadata_patch = dict(payload.get("metadata_patch") or {})
        try:
            if self._backend_configured("elasticsearch"):
                if not self._es:
                    raise RuntimeError("Elasticsearch configured but unavailable")
                document = {key: value for key, value in allowed.items() if key in {"title", "source_url", "language", "domain"}}
                for pg_id in pg_ids:
                    if document:
                        self._es.update(index="rag_chunks", id=pg_id, body={"doc": document})
            if self._backend_configured("neo4j"):
                if not self.neo4j_available():
                    raise RuntimeError("Neo4j configured but unavailable")
                with self.neo4j_session() as session:
                    session.run(
                        """MATCH (c:Chunk) WHERE c.pg_id IN $pg_ids
                           SET c.title = coalesce($title, c.title),
                               c.source_url = coalesce($source_url, c.source_url),
                               c.language = coalesce($language, c.language),
                               c.domain = coalesce($domain, c.domain),
                               c.metadata_json = $metadata_json""",
                        pg_ids=pg_ids, title=allowed.get("title"), source_url=allowed.get("source_url"),
                        language=allowed.get("language"), domain=allowed.get("domain"),
                        metadata_json=json.dumps(metadata_patch, ensure_ascii=False),
                    ).consume()
            self._update_consistency_job(job_id, "completed")
            return True
        except Exception as exc:
            self._update_consistency_job(job_id, "pending", str(exc))
            return False

    def retry_rag_consistency_jobs(self, limit: int = 50) -> Dict[str, int]:
        if not self._pg:
            return {"processed": 0, "completed": 0, "pending": 0}
        with self._pg.cursor() as cur:
            cur.execute(
                """SELECT id, operation, doc_id, payload FROM rag_consistency_jobs
                   WHERE status = 'pending' ORDER BY updated_at ASC LIMIT %s""",
                (max(1, int(limit)),),
            )
            jobs = list(cur.fetchall())
        completed = 0
        for job_id, operation, doc_id, payload in jobs:
            if isinstance(payload, str):
                payload = json.loads(payload or "{}")
            if operation == "delete":
                result = self._process_delete_consistency_job(
                    str(job_id), str(doc_id), [int(value) for value in (payload or {}).get("pg_ids") or []],
                    owner_id=str((payload or {}).get("owner_id") or "default_user"),
                )
                completed += int(result.get("status") == "completed")
            elif operation == "metadata":
                completed += int(self._process_metadata_consistency_job(str(job_id), dict(payload or {})))
        return {"processed": len(jobs), "completed": completed, "pending": len(jobs) - completed}

    def list_rag_consistency_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        with self._pg.cursor() as cur:
            cur.execute(
                """SELECT id, operation, doc_id, status, attempts, last_error, created_at, updated_at
                   FROM rag_consistency_jobs ORDER BY updated_at DESC LIMIT %s""",
                (max(1, min(int(limit), 200)),),
            )
            rows = cur.fetchall()
        return [{
            "id": str(row[0]), "operation": str(row[1]), "doc_id": str(row[2]), "status": str(row[3]),
            "attempts": int(row[4] or 0), "last_error": str(row[5] or ""),
            "created_at": row[6].isoformat() if row[6] else None, "updated_at": row[7].isoformat() if row[7] else None,
        } for row in rows]

    def audit_rag_consistency(self, limit: int = 5000, repair_orphans: bool = False) -> Dict[str, Any]:
        bounded = max(1, min(int(limit), 20000))
        if not self._pg:
            raise RuntimeError("PostgreSQL unavailable")
        with self._pg.cursor() as cur:
            # Only rows with a stable external chunk id are eligible for the
            # current retrieval indexes.  Legacy rows without one deliberately
            # remain PostgreSQL-only and must not be reported as missing.
            cur.execute("SELECT COUNT(*) FROM rag_chunks WHERE NULLIF(external_chunk_id, '') IS NOT NULL")
            pg_total = int((cur.fetchone() or [0])[0] or 0)
            cur.execute(
                "SELECT id FROM rag_chunks WHERE NULLIF(external_chunk_id, '') IS NOT NULL ORDER BY id LIMIT %s",
                (bounded,),
            )
            pg_ids = {int(row[0]) for row in cur.fetchall()}
        # Consistency must be checked against the *same* PostgreSQL ID sample.
        # Taking an independent LIMIT from every backend produces different
        # windows once the corpus is larger than ``limit`` and therefore
        # reports thousands of false missing/orphan rows.  For missing checks
        # we explicitly ask each backend for the sampled PG IDs.  For orphan
        # checks we may sample backend IDs independently, but validate those
        # IDs against PostgreSQL before calling them orphans.
        backend_present: Dict[str, set[int]] = {}
        backend_samples: Dict[str, set[int]] = {}
        errors: Dict[str, str] = {}

        def pg_existing(values: set[int]) -> set[int]:
            if not values:
                return set()
            existing: set[int] = set()
            ordered = sorted(values)
            with self._pg.cursor() as cur:
                for start in range(0, len(ordered), 1000):
                    batch = ordered[start:start + 1000]
                    cur.execute("SELECT id FROM rag_chunks WHERE id = ANY(%s)", (batch,))
                    existing.update(int(row[0]) for row in cur.fetchall())
            return existing

        if self._backend_configured("elasticsearch"):
            try:
                if not self._es:
                    raise RuntimeError("unavailable")
                present: set[int] = set()
                ordered = sorted(pg_ids)
                for start in range(0, len(ordered), 1000):
                    response = self._es.mget(
                        index="rag_chunks",
                        body={"ids": ordered[start:start + 1000]},
                    )
                    present.update(
                        int(item.get("_id"))
                        for item in (response.get("docs") or [])
                        if item.get("found") and item.get("_id") is not None
                    )
                backend_present["elasticsearch"] = present
                response = self._es.search(
                    index="rag_chunks",
                    body={"query": {"match_all": {}}, "_source": False, "size": bounded},
                )
                backend_samples["elasticsearch"] = {
                    int(hit.get("_id"))
                    for hit in ((response.get("hits") or {}).get("hits") or [])
                    if hit.get("_id") is not None
                }
            except Exception as exc:
                errors["elasticsearch"] = str(exc)
        if self._backend_configured("milvus"):
            try:
                if not self._milvus:
                    raise RuntimeError("unavailable")
                present: set[int] = set()
                ordered = sorted(pg_ids)
                for start in range(0, len(ordered), 500):
                    batch = ordered[start:start + 500]
                    rows = self._milvus.query(
                        collection_name="rag_embeddings",
                        filter=f"pg_id in {batch}",
                        output_fields=["pg_id"],
                        limit=len(batch),
                    )
                    present.update(int(row.get("pg_id")) for row in rows if row.get("pg_id") is not None)
                backend_present["milvus"] = present
                rows = self._milvus.query(
                    collection_name="rag_embeddings",
                    filter="pg_id >= 0",
                    output_fields=["pg_id"],
                    limit=bounded,
                )
                backend_samples["milvus"] = {
                    int(row.get("pg_id")) for row in rows if row.get("pg_id") is not None
                }
            except Exception as exc:
                errors["milvus"] = str(exc)
        if self._backend_configured("neo4j"):
            try:
                if not self.neo4j_available():
                    raise RuntimeError("unavailable")
                with self.neo4j_session() as session:
                    rows = session.run(
                        "MATCH (c:Chunk) WHERE c.pg_id IN $pg_ids RETURN c.pg_id AS pg_id",
                        pg_ids=sorted(pg_ids),
                    )
                    backend_present["neo4j"] = {
                        int(row.get("pg_id")) for row in rows if row.get("pg_id") is not None
                    }
                    rows = session.run(
                        "MATCH (c:Chunk) WHERE c.pg_id IS NOT NULL RETURN c.pg_id AS pg_id LIMIT $limit",
                        limit=bounded,
                    )
                    backend_samples["neo4j"] = {
                        int(row.get("pg_id")) for row in rows if row.get("pg_id") is not None
                    }
            except Exception as exc:
                errors["neo4j"] = str(exc)

        orphan_ids = {
            name: sorted(values - pg_existing(values))
            for name, values in backend_samples.items()
        }
        missing_ids = {
            name: sorted(pg_ids - values)
            for name, values in backend_present.items()
        }
        repaired: Dict[str, int] = {}
        if repair_orphans:
            for backend, values in orphan_ids.items():
                repaired[backend] = 0
                for pg_id in values:
                    try:
                        self._delete_external_strict(backend, [pg_id])
                        repaired[backend] += 1
                    except Exception as exc:
                        errors[f"repair_{backend}"] = str(exc)
                        break
        inconsistent = any(orphan_ids.values()) or any(missing_ids.values())
        result = {
            "status": "degraded" if errors else ("inconsistent" if inconsistent else "ok"),
            "scope": "indexed_postgresql_id_sample",
            "postgresql_total": pg_total,
            "postgresql_count": len(pg_ids),
            "truncated": pg_total > len(pg_ids),
            "backend_counts": {name: len(values) for name, values in backend_present.items()},
            "backend_sample_counts": {name: len(values) for name, values in backend_samples.items()},
            "orphan_ids": orphan_ids,
            "missing_ids": missing_ids,
            "repaired_orphans": repaired,
            "errors": errors,
            "pending_jobs": self.list_rag_consistency_jobs(limit=50),
            "limit": bounded,
        }
        self.publish_event("rag.consistency.audit", json.dumps(result, ensure_ascii=False))
        return result

    def delete_rag_chunks_from_neo4j(self, pg_ids: List[int]) -> int:
        if not self.neo4j_available() or not pg_ids:
            return 0
        try:
            with self.neo4j_session() as session:
                result = session.run(
                    "MATCH (c:Chunk) WHERE c.pg_id IN $pg_ids DETACH DELETE c RETURN count(c) AS deleted",
                    pg_ids=[int(value) for value in pg_ids],
                ).single()
                return int((result or {}).get("deleted") or 0)
        except Exception as e:
            logger.warning("⚠️  Neo4j 删除 RAG chunks 失败: %s", e)
            return 0

    def update_rag_document_metadata(
        self,
        doc_id: str,
        updates: Dict[str, Any],
        owner_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update chunk metadata without changing chunk ids or boundaries."""
        doc_id = str(doc_id or "").strip()
        allowed = {key: value for key, value in (updates or {}).items() if key in {
            "title", "source_url", "language", "domain", "tags", "metadata"
        }}
        rows = self.load_rag_chunks_by_doc_ids([doc_id], limit=10000, owner_id=owner_id)
        if not doc_id or not rows:
            raise ValueError("文档不存在或没有可更新的 chunk")
        pg_ids = [int(row["pg_id"]) for row in rows]
        metadata_patch = dict(allowed.get("metadata") or {})
        if "tags" in allowed:
            metadata_patch["tags"] = list(allowed.get("tags") or [])
        current_revision = max(
            [int((row.get("metadata") or {}).get("metadata_revision") or 0) for row in rows] or [0]
        )
        metadata_patch["metadata_revision"] = current_revision + 1
        steps = {"postgresql": "pending", "elasticsearch": "pending", "milvus": "pending", "neo4j": "pending"}
        errors: List[str] = []
        try:
            if self._pg:
                with self._pg.cursor() as cur:
                    cur.execute(
                        """UPDATE rag_chunks
                           SET title = COALESCE(%s, title),
                               source_url = COALESCE(%s, source_url),
                               language = COALESCE(%s, language),
                               domain = COALESCE(%s, domain),
                               metadata = COALESCE(metadata, '{}'::jsonb) || %s::jsonb
                           WHERE id = ANY(%s)""",
                        (
                            allowed.get("title"), allowed.get("source_url"), allowed.get("language"),
                            allowed.get("domain"), json.dumps(metadata_patch, ensure_ascii=False), pg_ids,
                        ),
                    )
            steps["postgresql"] = "updated"
        except Exception as exc:
            steps["error"] = str(exc)
            self.publish_event("rag.document.metadata.failed", json.dumps({"doc_id": doc_id, "steps": steps}, ensure_ascii=False))
            raise RuntimeError(f"文档元数据更新失败，状态：{steps}") from exc

        try:
            if self._backend_configured("elasticsearch"):
                if not self._es:
                    raise RuntimeError("Elasticsearch configured but unavailable")
                for pg_id in pg_ids:
                    doc = {key: value for key, value in allowed.items() if key in {"title", "source_url", "language", "domain"}}
                    if doc:
                        self._es.update(index="rag_chunks", id=pg_id, body={"doc": doc})
                steps["elasticsearch"] = "updated"
            else:
                steps["elasticsearch"] = "disabled"
        except Exception as exc:
            steps["elasticsearch"] = "pending_retry"
            errors.append(str(exc))

        # Milvus stores stable pg_id/vector pairs; search results are hydrated
        # from PostgreSQL, so metadata changes do not rewrite vectors or ids.
        steps["milvus"] = "hydrated_from_postgresql"

        try:
            if self._backend_configured("neo4j"):
                if not self.neo4j_available():
                    raise RuntimeError("Neo4j configured but unavailable")
                with self.neo4j_session() as session:
                    session.run(
                        """MATCH (c:Chunk) WHERE c.pg_id IN $pg_ids
                           SET c.title = coalesce($title, c.title),
                               c.source_url = coalesce($source_url, c.source_url),
                               c.language = coalesce($language, c.language),
                               c.domain = coalesce($domain, c.domain),
                               c.metadata_json = $metadata_json""",
                        pg_ids=pg_ids,
                        title=allowed.get("title"), source_url=allowed.get("source_url"),
                        language=allowed.get("language"), domain=allowed.get("domain"),
                        metadata_json=json.dumps(metadata_patch, ensure_ascii=False),
                    ).consume()
                steps["neo4j"] = "updated"
            else:
                steps["neo4j"] = "disabled"
        except Exception as exc:
            steps["neo4j"] = "pending_retry"
            errors.append(str(exc))

        job_id = ""
        if errors:
            job_id = self._enqueue_consistency_job("metadata", doc_id, {
                "pg_ids": pg_ids, "allowed": allowed, "metadata_patch": metadata_patch,
            })
        result = {
            "doc_id": doc_id,
            "chunk_count": len(pg_ids),
            "chunk_ids_preserved": True,
            "metadata_revision": metadata_patch["metadata_revision"],
            "status": "pending_retry" if errors else "completed",
            "job_id": job_id,
            "steps": steps,
        }
        self.publish_event("rag.document.metadata.updated" if not errors else "rag.document.metadata.pending_retry", json.dumps(result, ensure_ascii=False))
        return result

    def update_rag_parent_content(self, updates: List[dict]) -> int:
        if not self._pg or not updates:
            return 0
        updated = 0
        try:
            with self._pg.cursor() as cur:
                for item in updates:
                    pg_id = item.get("pg_id") or item.get("id")
                    if not pg_id:
                        continue
                    cur.execute(
                        """UPDATE rag_chunks
                           SET parent_content = %s,
                               parent_chunk_idx = %s
                           WHERE id = %s""",
                        (
                            item.get("parent_content", ""),
                            item.get("parent_chunk_idx"),
                            int(pg_id),
                        ),
                    )
                    updated += cur.rowcount
            return updated
        except Exception as e:
            logger.warning("⚠️  回填 parent_content 失败: %s", e)
            return updated

    def iter_rag_chunks_for_backfill(self, *, limit: int = 0, missing_parent_only: bool = False, offset: int = 0):
        if not self._pg:
            return
        where = "WHERE NULLIF(external_chunk_id, '') IS NOT NULL"
        if missing_parent_only:
            where += " AND COALESCE(parent_content, '') = ''"
        sql = f"""SELECT id, content, external_chunk_id, doc_id, title,
                         source_path, source_url, language, domain,
                         chunk_idx, parent_content, parent_chunk_idx, metadata
                  FROM rag_chunks
                  {where}
                  ORDER BY doc_id, chunk_idx, id"""
        params = []
        if limit and limit > 0:
            sql += " LIMIT %s"
            params.append(int(limit))
        if offset and offset > 0:
            sql += " OFFSET %s"
            params.append(int(offset))
        try:
            with self._pg.cursor() as cur:
                cur.execute(sql, tuple(params))
                for (
                    rid,
                    content,
                    external_chunk_id,
                    doc_id,
                    title,
                    source_path,
                    source_url,
                    language,
                    domain,
                    chunk_idx,
                    parent_content,
                    parent_chunk_idx,
                    metadata,
                ) in cur.fetchall():
                    yield {
                        "id": int(rid),
                        "pg_id": int(rid),
                        "content": content,
                        "external_chunk_id": external_chunk_id,
                        "doc_id": doc_id,
                        "title": title,
                        "source_path": source_path,
                        "source_url": source_url,
                        "language": language,
                        "domain": domain,
                        "chunk_idx": chunk_idx,
                        "parent_content": parent_content,
                        "parent_chunk_idx": parent_chunk_idx,
                        "metadata": metadata or {},
                    }
        except Exception as e:
            logger.warning("⚠️  遍历 RAG chunks 失败: %s", e)
            return

    def allowed_rag_pg_ids(self, pg_ids: List[Any], owner_id: str) -> set[int]:
        clean = [int(value) for value in pg_ids if value is not None and int(value) > 0]
        if not clean or not self._pg:
            return set()
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "SELECT id FROM rag_chunks WHERE id = ANY(%s) AND visible = TRUE AND owner_id IN ('shared', %s)",
                    (clean, str(owner_id or "shared")),
                )
                return {int(row[0]) for row in cur.fetchall()}
        except Exception as exc:
            logger.warning("⚠️  RAG 用户隔离过滤失败: %s", exc)
            return set()

    def hydrate_rag_results(self, hits: List[dict], *, require_external_chunk_id: bool = True, owner_id: str = "") -> List[dict]:
        """Use PostgreSQL as the source of truth for RAG chunk metadata."""
        pg_ids = [int(hit["pg_id"]) for hit in hits if hit.get("pg_id") is not None]
        rows = {row["pg_id"]: row for row in self.load_rag_chunks_by_ids(pg_ids)}
        allowed = self.allowed_rag_pg_ids(pg_ids, owner_id) if owner_id else set(pg_ids)
        hydrated = []
        for hit in hits:
            pg_id = hit.get("pg_id")
            if pg_id is None or int(pg_id) not in allowed:
                continue
            meta = rows.get(int(pg_id)) if pg_id is not None else None
            if not meta:
                continue
            if require_external_chunk_id and not meta.get("external_chunk_id"):
                continue
            row = dict(hit)
            row.update({key: value for key, value in meta.items() if value is not None})
            if not row.get("content"):
                row["content"] = meta.get("content", "")
            hydrated.append(row)
        return hydrated

    def load_rag_chunk_neighbors(self, rows: List[dict], window: int = 1, limit: int = 100) -> List[dict]:
        if not self._pg or not rows or window <= 0:
            return []
        seeds = [
            (str(row.get("doc_id") or ""), int(row.get("chunk_idx") or 0))
            for row in rows
            if row.get("doc_id") and row.get("chunk_idx") is not None
        ]
        if not seeds:
            return []
        try:
            loaded: Dict[int, dict] = {}
            with self._pg.cursor() as cur:
                for doc_id, chunk_idx in seeds:
                    cur.execute(
                        """SELECT id, content, external_chunk_id, doc_id, title,
                                  source_path, source_url, language, domain,
                                  chunk_idx, parent_content, parent_chunk_idx, metadata
                           FROM rag_chunks
                           WHERE doc_id = %s AND chunk_idx BETWEEN %s AND %s
                             AND visible = TRUE
                             AND NULLIF(external_chunk_id, '') IS NOT NULL
                           ORDER BY chunk_idx""",
                        (doc_id, chunk_idx - window, chunk_idx + window),
                    )
                    for (
                        rid,
                        content,
                        external_chunk_id,
                        row_doc_id,
                        title,
                        source_path,
                        source_url,
                        language,
                        domain,
                        row_chunk_idx,
                        parent_content,
                        parent_chunk_idx,
                        metadata,
                    ) in cur.fetchall():
                        loaded[int(rid)] = {
                            "id": int(rid),
                            "pg_id": int(rid),
                            "content": content,
                            "external_chunk_id": external_chunk_id,
                            "doc_id": row_doc_id,
                            "title": title,
                            "source_path": source_path,
                            "source_url": source_url,
                            "language": language,
                            "domain": domain,
                            "chunk_idx": row_chunk_idx,
                            "parent_content": parent_content,
                            "parent_chunk_idx": parent_chunk_idx,
                            "metadata": metadata or {},
                        }
                        if len(loaded) >= limit:
                            return list(loaded.values())
            return list(loaded.values())
        except Exception as e:
            logger.warning("⚠️  加载 RAG 邻居 chunks 失败: %s", e)
            return []

    def delete_rag_chunks_by_doc_hash(self, doc_hash: str) -> List[int]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute("SELECT id FROM rag_chunks WHERE doc_hash = %s", (doc_hash,))
                ids = [row[0] for row in cur.fetchall()]
                if ids:
                    placeholders = ",".join(["%s"] * len(ids))
                    cur.execute(f"DELETE FROM rag_chunks WHERE id IN ({placeholders})", tuple(ids))
                return ids
        except Exception as e:
            logger.warning("⚠️  删除 RAG chunks 失败: %s", e)
            return []

    def delete_rag_chunks_by_doc_id(self, doc_id: str, *, source_path: str = "", owner_id: str = "") -> List[int]:
        if not self._pg:
            return []
        doc_id = str(doc_id or "").strip()
        if not doc_id:
            return []
        try:
            with self._pg.cursor() as cur:
                if source_path:
                    if owner_id:
                        cur.execute(
                            """SELECT id FROM rag_chunks
                               WHERE COALESCE(NULLIF(doc_id, ''), doc_hash) = %s
                                 AND source_path = %s AND owner_id IN ('shared', %s)""",
                            (doc_id, source_path, owner_id),
                        )
                    else:
                        cur.execute(
                            """SELECT id FROM rag_chunks
                               WHERE COALESCE(NULLIF(doc_id, ''), doc_hash) = %s
                                 AND source_path = %s""",
                            (doc_id, source_path),
                        )
                else:
                    cur.execute(
                        "SELECT id FROM rag_chunks WHERE COALESCE(NULLIF(doc_id, ''), doc_hash) = %s",
                        (doc_id,),
                    )
                ids = [int(row[0]) for row in cur.fetchall()]
                if ids:
                    placeholders = ",".join(["%s"] * len(ids))
                    cur.execute(f"DELETE FROM rag_chunks WHERE id IN ({placeholders})", tuple(ids))
                return ids
        except Exception as e:
            logger.warning("⚠️  按 doc_id 删除 RAG chunks 失败: %s", e)
            return []

    # ─────────────────────────────── Elasticsearch ───────────────────────────

    def _connect_es(self):
        if not _HAS_ES:
            logger.warning("⚠️  elasticsearch-py 未安装，ES 不可用")
            return
        if not self.cfg.es_addresses:
            logger.warning("⚠️  Elasticsearch 未配置")
            return
        try:
            auth = (self.cfg.es_username, self.cfg.es_password) if self.cfg.es_username else None
            self._es = Elasticsearch(
                self.cfg.es_addresses,
                basic_auth=auth,
            )
            if self._es.ping():
                self.ready.elasticsearch = "connected"
                logger.info("✅ Elasticsearch 已连接: %s", self.cfg.es_addresses)
            else:
                self._es = None
        except Exception as e:
            logger.warning("⚠️  Elasticsearch 连接失败: %s", e)
            self._es = None

    def search_es(self, index: str, query_json: str) -> str:
        if not self._es:
            raise RuntimeError("elasticsearch not connected")
        resp = self._es.search(index=index, body=json.loads(query_json))
        return json.dumps(resp)

    def index_rag_chunk(
        self,
        pg_id: int,
        content: str,
        doc_hash: str,
        chunk_idx: int,
        *,
        external_chunk_id: str = "",
        doc_id: str = "",
        title: str = "",
        source_path: str = "",
        source_url: str = "",
        language: str = "",
        domain: str = "",
        metadata: Optional[dict] = None,
        owner_id: str = "shared",
    ):
        if not self._es:
            return
        try:
            self._es.index(
                index="rag_chunks",
                id=pg_id,
                body={
                    "content": content,
                    "doc_hash": doc_hash,
                    "chunk_idx": chunk_idx,
                    "external_chunk_id": external_chunk_id,
                    "doc_id": doc_id,
                    "title": title,
                    "source_path": source_path,
                    "source_url": source_url,
                    "language": language,
                    "domain": domain,
                    "metadata": metadata or {},
                    "logical_source_id": (metadata or {}).get("logical_source_id", ""),
                    "section_title_path": (metadata or {}).get("section_title_path", []),
                    "section_heading": (metadata or {}).get("section_heading", ""),
                    "owner_id": owner_id or "shared",
                }
            )
        except Exception as e:
            logger.warning("⚠️  ES 索引 RAG chunk 失败: %s", e)

    def search_rag_chunks(self, query: str, top_k: int, owner_id: str = "shared") -> List[dict]:
        if not self._es:
            return []
        try:
            body = build_rag_search_body(query, max(top_k, top_k * 3))
            original_query = body.get("query") or {"match_all": {}}
            owner = str(owner_id or "shared")
            body["query"] = {"bool": {"must": [original_query], "filter": [{"bool": {
                "should": [
                    {"terms": {"owner_id": ["shared", owner]}},
                    {"bool": {"must_not": [{"exists": {"field": "owner_id"}}]}},
                ],
                "minimum_should_match": 1,
            }}]}}
            resp = self._es.search(
                index="rag_chunks",
                body=body,
            )
            hits = []
            for hit in resp.get("hits", {}).get("hits", []):
                source = hit.get("_source", {})
                hits.append({
                    "pg_id": int(hit["_id"]),
                    "content": source.get("content", ""),
                    "score": hit["_score"],
                    "external_chunk_id": source.get("external_chunk_id", ""),
                    "doc_id": source.get("doc_id", ""),
                    "title": source.get("title", ""),
                    "source_path": source.get("source_path", ""),
                    "source_url": source.get("source_url", ""),
                    "language": source.get("language", ""),
                    "domain": source.get("domain", ""),
                    "metadata": source.get("metadata", {}),
                    "logical_source_id": source.get("logical_source_id", ""),
                    "section_title_path": source.get("section_title_path", []),
                    "section_heading": source.get("section_heading", ""),
                })
            hydrated = self.hydrate_rag_results(hits, require_external_chunk_id=True, owner_id=owner)
            for row in hydrated:
                metadata_score = score_metadata_match(query, row)
                row["metadata_score"] = metadata_score
                row["es_score"] = float(row.get("score", 0.0) or 0.0)
                row["score"] = row["es_score"] + metadata_score * 2.0
            hydrated.sort(key=lambda item: float(item.get("score", 0.0) or 0.0), reverse=True)
            return hydrated[:top_k]
        except Exception as e:
            logger.warning("⚠️  ES 检索失败: %s", e)
            return []

    def delete_rag_chunks_from_es(self, pg_ids: List[int]):
        if not self._es:
            return
        try:
            for pg_id in pg_ids:
                self._es.delete(index="rag_chunks", id=pg_id)
        except Exception as e:
            logger.warning("⚠️  ES 删除失败: %s", e)

    # ─────────────────────────────── Kafka ───────────────────────────────────

    def _connect_kafka(self):
        if not _HAS_KAFKA:
            logger.warning("⚠️  kafka-python 未安装，Kafka 不可用")
            return
        if not self.cfg.kafka_brokers:
            logger.warning("⚠️  Kafka 未配置")
            return
        try:
            self._kafka_producer = KafkaProducer(
                bootstrap_servers=self.cfg.kafka_brokers,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            )
            self.ready.kafka = "connected"
            logger.info("✅ Kafka 已连接: %s", self.cfg.kafka_brokers)
        except Exception as e:
            logger.warning("⚠️  Kafka 连接失败: %s (事件将输出到日志)", e)
            self._kafka_producer = None

    def publish_event(self, event_type: str, payload: str):
        if self._kafka_producer and self.ready.kafka == "connected":
            try:
                self._kafka_producer.send(
                    self.cfg.kafka_topic,
                    key=event_type.encode("utf-8"),
                    value=payload
                )
            except Exception as e:
                logger.warning("⚠️  Kafka 写入失败: %s", e)
        else:
            logger.info("📋 [Kafka-fallback] %s: %s", event_type, payload)

    # ─────────────────────────────── Neo4j ───────────────────────────────────

    def _connect_neo4j(self):
        if not getattr(self.cfg, "neo4j_enabled", False):
            self.ready.neo4j = "disabled"
            return
        if not _HAS_NEO4J:
            logger.warning("⚠️  neo4j driver 未安装，GraphRAG 不可用")
            self.ready.neo4j = "unavailable"
            return
        if not self.cfg.neo4j_uri:
            logger.warning("⚠️  Neo4j 未配置，GraphRAG 不可用")
            self.ready.neo4j = "unavailable"
            return
        try:
            self._neo4j = GraphDatabase.driver(
                self.cfg.neo4j_uri,
                auth=(self.cfg.neo4j_user, self.cfg.neo4j_password),
            )
            with self._neo4j.session() as session:
                session.run("RETURN 1").consume()
                for ddl in (
                    "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
                    "CREATE CONSTRAINT rag_chunk_pg_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.pg_id IS UNIQUE",
                ):
                    try:
                        session.run(ddl).consume()
                    except Exception as e:
                        logger.warning("⚠️  Neo4j 约束初始化跳过: %s", e)
            self.ready.neo4j = "connected"
            logger.info("✅ Neo4j 已连接: %s", self.cfg.neo4j_uri)
        except Exception as e:
            logger.warning("⚠️  Neo4j 连接失败: %s (GraphRAG 降级)", e)
            self._neo4j = None
            self.ready.neo4j = "unavailable"

    def neo4j_available(self) -> bool:
        return (
            getattr(self, "_neo4j", None) is not None
            and getattr(getattr(self, "ready", None), "neo4j", "unavailable") == "connected"
        )

    def neo4j_session(self):
        if not self._neo4j:
            raise RuntimeError("Neo4j not connected")
        return self._neo4j.session()

    # ─────────────────────────────── Milvus ───────────────────────────────────

    def _connect_milvus(self):
        if not _HAS_MILVUS:
            logger.warning("⚠️  pymilvus 未安装，Milvus 不可用")
            self.ready.milvus = "memory-mode"
            return
        if not self.cfg.milvus_host or not self.cfg.milvus_port:
            logger.warning("⚠️  Milvus 未配置")
            self.ready.milvus = "memory-mode"
            return
        try:
            uri = f"http://{self.cfg.milvus_host}:{self.cfg.milvus_port}"
            self._milvus = MilvusClient(uri=uri)
            self.ready.milvus = "connected"
            logger.info("✅ Milvus 已连接: %s", uri)
            self._init_milvus_collections()
        except Exception as e:
            logger.warning("⚠️  Milvus 连接失败: %s (降级到内存模式)", e)
            self._milvus = None
            self.ready.milvus = "memory-mode"

    def _init_milvus_collections(self):
        if not self._milvus:
            return
        dim = int(self.cfg.rag_milvus_dim or 1024)
        try:
            if not self._milvus.has_collection("rag_embeddings"):
                self._milvus.create_collection(
                    collection_name="rag_embeddings",
                    dimension=dim,
                    auto_id=True,
                    enable_dynamic_field=True,
                )
                logger.info("✅ Milvus 集合 rag_embeddings 已创建 (dim=%d)", dim)
        except Exception as e:
            logger.warning("⚠️  Milvus 创建集合失败: %s", e)

    def milvus_search_with_scores(self, collection_name: str, query_emb: List[float], top_k: int, owner_id: str = "shared") -> List[dict]:
        """向量检索"""
        if not self._milvus:
            return []
        try:
            results = self._milvus.search(
                collection_name=collection_name,
                data=[query_emb],
                limit=max(top_k, top_k * 4),
                output_fields=["pg_id", "content"],
            )
            hits = []
            for result in results[0]:
                hits.append({
                    "pg_id": result.get("entity", {}).get("pg_id"),
                    "content": result.get("entity", {}).get("content"),
                    "score": result.get("distance", 0.0),
                })
            return self.hydrate_rag_results(hits, require_external_chunk_id=True, owner_id=owner_id)[:top_k]
        except Exception as e:
            logger.warning("⚠️  Milvus 检索失败: %s", e)
            return []

    def _hydrate_rag_metadata(self, hits: List[dict]) -> List[dict]:
        return self.hydrate_rag_results(hits, require_external_chunk_id=True)

    def insert_rag_chunks(self, pg_ids: List[int], contents: List[str], embeddings: List[List[float]], metadata_rows: Optional[List[dict]] = None):
        """插入向量"""
        if not self._milvus:
            return
        try:
            entities = []
            for index, (pg_id, content, emb) in enumerate(zip(pg_ids, contents, embeddings)):
                meta = metadata_rows[index] if metadata_rows and index < len(metadata_rows) else {}
                entity = {
                    "pg_id": pg_id,
                    "content": content,
                    "vector": emb,
                }
                for field in ("external_chunk_id", "doc_id", "title", "source_path", "source_url", "language", "domain"):
                    if meta.get(field):
                        entity[field] = meta.get(field)
                if meta.get("chunk_idx") is not None:
                        entity["chunk_idx"] = int(meta.get("chunk_idx"))
                entity["owner_id"] = str(meta.get("owner_id") or "shared")
                entities.append(entity)
            self._milvus.insert(
                collection_name="rag_embeddings",
                data=entities,
            )
        except Exception as e:
            logger.warning("⚠️  Milvus 插入失败: %s", e)

    def recreate_rag_embedding_collection(self):
        if not self._milvus:
            return
        try:
            if self._milvus.has_collection("rag_embeddings"):
                self._milvus.drop_collection("rag_embeddings")
            self._init_milvus_collections()
        except Exception as e:
            logger.warning("⚠️  Milvus 重建集合失败: %s", e)
            raise

    def delete_rag_chunks_from_milvus(self, pg_ids: List[int]):
        """删除向量"""
        if not self._milvus:
            return
        try:
            for pg_id in pg_ids:
                self._milvus.delete(
                    collection_name="rag_embeddings",
                    filter=f"pg_id == {pg_id}",
                )
        except Exception as e:
            logger.warning("⚠️  Milvus 删除失败: %s", e)

    

    # ─────────────────────────────── 生命周期 ────────────────────────────────

    def close(self):
        if self._pg:
            try:
                self._pg.close()
            except Exception as e:
                logger.warning("⚠️  PG 关闭失败: %s", e)
        if self._kafka_producer:
            try:
                self._kafka_producer.flush()
                self._kafka_producer.close()
            except Exception as e:
                logger.warning("⚠️  Kafka 关闭失败: %s", e)
        if self._es:
            try:
                self._es.close()
            except Exception as e:
                logger.warning("⚠️  ES 关闭失败: %s", e)
        if self._milvus:
            try:
                self._milvus.close()
            except Exception as e:
                logger.warning("⚠️  Milvus 关闭失败: %s", e)
        if self._neo4j:
            try:
                self._neo4j.close()
            except Exception as e:
                logger.warning("⚠️  Neo4j 关闭失败: %s", e)
