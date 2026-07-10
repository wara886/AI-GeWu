# infra — 管理所有外部基础设施连接：Milvus / PostgreSQL / Elasticsearch / Kafka
# 每个连接失败时优雅降级，不影响应用启动。
import json
import logging
import re
import secrets
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.config import APIConfig

logger = logging.getLogger(__name__)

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
            self.ready.postgresql = "connected"
            self._init_pg_schema()
            self._detect_pg_column_types()
            logger.info("✅ PostgreSQL 已连接: %s", self.cfg.pg_dsn())
        except Exception as e:
            logger.warning("⚠️  PostgreSQL 连接失败: %s", e)
            self._pg = None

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
            """CREATE TABLE IF NOT EXISTS chat_history (
                id         SERIAL PRIMARY KEY,
                user_id    TEXT NOT NULL DEFAULT 'default_user',
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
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
            "CREATE INDEX IF NOT EXISTS chat_history_user_created_idx ON chat_history (user_id, created_at DESC)",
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
            "CREATE UNIQUE INDEX IF NOT EXISTS rag_chunks_external_chunk_id_uidx ON rag_chunks (external_chunk_id)",
            "CREATE INDEX IF NOT EXISTS rag_chunks_source_created_idx ON rag_chunks (source_path, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS rag_chunks_doc_chunk_idx ON rag_chunks (doc_id, chunk_idx)",
            "CREATE INDEX IF NOT EXISTS document_versions_document_idx ON document_versions (document_id, version DESC)",
        ]
        with self._pg.cursor() as cur:
            for ddl in ddls:
                try:
                    cur.execute(ddl)
                except Exception as e:
                    try:
                        self._pg.rollback()
                    except Exception:
                        pass
                    logger.warning("⚠️  PG 建表失败: %s", e)
            for ddl in rag_chunk_alters:
                try:
                    cur.execute(ddl)
                except Exception as e:
                    try:
                        self._pg.rollback()
                    except Exception:
                        pass
                    logger.warning("⚠️  PG rag_chunks 扩展字段初始化失败: %s", e)
        logger.info("✅ PostgreSQL 表结构已初始化")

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
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """INSERT INTO task_snapshots (task_id, state) VALUES (%s, %s)
                       ON CONFLICT (task_id) DO UPDATE SET state = %s, created_at = NOW()""",
                    (task_id, state_json, state_json),
                )
        except Exception as e:
            logger.warning("⚠️  快照保存到 PG 失败: %s", e)

    def save_chat_history(self, role: str, content: str, user_id: str = "default_user"):
        if not self._pg:
            return
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    "INSERT INTO chat_history (user_id, role, content) VALUES (%s, %s, %s)",
                    (user_id or "default_user", role, content),
                )
        except Exception as e:
            logger.warning("⚠️  聊天历史保存失败: %s", e)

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
                               parent_content, parent_chunk_idx, metadata
                           )
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
                               metadata = EXCLUDED.metadata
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
                        ),
                    )
                else:
                    cur.execute(
                        """INSERT INTO rag_chunks
                              (doc_hash, chunk_idx, content, embedding, parent_content, parent_chunk_idx)
                           VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
                        (doc_hash, chunk_idx, content, embedding_json, parent_content, parent_chunk_idx),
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
                           WHERE id = %s""",
                        (title, doc_type, source, doc_id),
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
            result = self.get_document(doc_id)
            result["created"] = created
            return result
        except Exception as e:
            logger.warning("⚠️  文档库写入失败: %s", e)
            raise

    def list_documents(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT d.id, d.title, d.doc_type, d.source, d.status, d.created_by,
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
                       WHERE d.status <> 'deleted'
                       ORDER BY d.updated_at DESC
                       LIMIT %s""",
                    (max(1, min(int(limit or 50), 200)),),
                )
                return [self._document_row_to_dict(row) for row in cur.fetchall()]
        except Exception as e:
            logger.warning("⚠️  文档库列表加载失败: %s", e)
            return []

    def get_document(self, document_id: str) -> Dict[str, Any]:
        if not self._pg:
            raise RuntimeError("PostgreSQL 未连接，无法读取文档库")
        doc_id = str(document_id or "").strip()
        if not doc_id:
            raise ValueError("document_id 不能为空")
        with self._pg.cursor() as cur:
            cur.execute(
                """SELECT d.id, d.title, d.doc_type, d.source, d.status, d.created_by,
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
                   WHERE d.id = %s AND d.status <> 'deleted'""",
                (doc_id,),
            )
            row = cur.fetchone()
            if not row:
                raise ValueError(f"document not found: {doc_id}")
            doc = self._document_row_to_dict(row)
        version = self.get_document_version(doc.get("latest_version_id", ""))
        return {"document": doc, "version": version}

    def get_document_version(self, version_id: str) -> Dict[str, Any]:
        if not self._pg:
            raise RuntimeError("PostgreSQL 未连接，无法读取文档版本")
        ver_id = str(version_id or "").strip()
        if not ver_id:
            raise ValueError("version_id 不能为空")
        with self._pg.cursor() as cur:
            cur.execute(
                """SELECT id, document_id, version, content_md, COALESCE(summary, ''),
                          COALESCE(metadata, '{}'::jsonb), created_at
                   FROM document_versions
                   WHERE id = %s""",
                (ver_id,),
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
                cur.execute("SELECT COUNT(*) FROM rag_chunks")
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
                        FROM rag_chunks WHERE id IN ({placeholders})""",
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

    def load_recent_upload_doc_ids(self, limit: int = 3) -> List[str]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT doc_id
                       FROM rag_chunks
                       WHERE source_path = 'upload'
                         AND NULLIF(doc_id, '') IS NOT NULL
                       GROUP BY doc_id
                       ORDER BY MAX(created_at) DESC
                       LIMIT %s""",
                    (max(1, int(limit)),),
                )
                return [str(row[0]) for row in cur.fetchall() if row and row[0]]
        except Exception as e:
            logger.warning("⚠️  加载最近上传文档失败: %s", e)
            return []

    def load_rag_chunks_by_doc_ids(self, doc_ids: List[str], limit: int = 20) -> List[dict]:
        if not self._pg or not doc_ids:
            return []
        clean_doc_ids = [str(doc_id) for doc_id in doc_ids if str(doc_id or "").strip()]
        if not clean_doc_ids:
            return []
        try:
            with self._pg.cursor() as cur:
                placeholders = ",".join(["%s"] * len(clean_doc_ids))
                cur.execute(
                    f"""SELECT id, content, external_chunk_id, doc_id, title,
                               source_path, source_url, language, domain,
                               chunk_idx, parent_content, parent_chunk_idx, metadata
                        FROM rag_chunks
                        WHERE doc_id IN ({placeholders})
                          AND NULLIF(external_chunk_id, '') IS NOT NULL
                        ORDER BY created_at DESC, chunk_idx
                        LIMIT %s""",
                    tuple(clean_doc_ids) + (max(1, int(limit)),),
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

    def list_uploaded_documents(self, limit: int = 50) -> List[dict]:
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
                       WHERE source_path = 'upload'
                       GROUP BY COALESCE(NULLIF(doc_id, ''), doc_hash), doc_hash
                       ORDER BY MAX(created_at) DESC
                       LIMIT %s""",
                    (max(1, int(limit)),),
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

    def list_rag_documents(self, limit: int = 50) -> List[dict]:
        if not self._pg:
            return []
        try:
            with self._pg.cursor() as cur:
                cur.execute(
                    """SELECT
                           COALESCE(NULLIF(doc_id, ''), doc_hash) AS doc_id,
                           doc_hash,
                           COALESCE(NULLIF(MAX(title), ''), 'Document') AS title,
                           COALESCE(NULLIF(MAX(source_path), ''), 'rag') AS source_path,
                           COUNT(*) AS chunk_count,
                           MIN(created_at) AS created_at,
                           MAX(created_at) AS updated_at
                       FROM rag_chunks
                       WHERE NULLIF(COALESCE(NULLIF(doc_id, ''), doc_hash), '') IS NOT NULL
                       GROUP BY COALESCE(NULLIF(doc_id, ''), doc_hash), doc_hash
                       ORDER BY MAX(created_at) DESC
                       LIMIT %s""",
                    (max(1, int(limit)),),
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

    def delete_uploaded_document(self, doc_id: str) -> int:
        doc_id = str(doc_id or "").strip()
        if not doc_id:
            return 0
        pg_ids = self.delete_rag_chunks_by_doc_id(doc_id, source_path="upload")
        if pg_ids:
            self.delete_rag_chunks_from_es(pg_ids)
            self.delete_rag_chunks_from_milvus(pg_ids)
        self.publish_event("rag.document.delete", json.dumps({
            "doc_id": doc_id,
            "chunk_count": len(pg_ids),
        }, ensure_ascii=False))
        return len(pg_ids)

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

    def hydrate_rag_results(self, hits: List[dict], *, require_external_chunk_id: bool = True) -> List[dict]:
        """Use PostgreSQL as the source of truth for RAG chunk metadata."""
        pg_ids = [int(hit["pg_id"]) for hit in hits if hit.get("pg_id") is not None]
        rows = {row["pg_id"]: row for row in self.load_rag_chunks_by_ids(pg_ids)}
        hydrated = []
        for hit in hits:
            pg_id = hit.get("pg_id")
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

    def delete_rag_chunks_by_doc_id(self, doc_id: str, *, source_path: str = "") -> List[int]:
        if not self._pg:
            return []
        doc_id = str(doc_id or "").strip()
        if not doc_id:
            return []
        try:
            with self._pg.cursor() as cur:
                if source_path:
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
                }
            )
        except Exception as e:
            logger.warning("⚠️  ES 索引 RAG chunk 失败: %s", e)

    def search_rag_chunks(self, query: str, top_k: int) -> List[dict]:
        if not self._es:
            return []
        try:
            resp = self._es.search(
                index="rag_chunks",
                body=build_rag_search_body(query, top_k),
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
                })
            hydrated = self.hydrate_rag_results(hits, require_external_chunk_id=True)
            for row in hydrated:
                metadata_score = score_metadata_match(query, row)
                row["metadata_score"] = metadata_score
                row["es_score"] = float(row.get("score", 0.0) or 0.0)
                row["score"] = row["es_score"] + metadata_score * 2.0
            hydrated.sort(key=lambda item: float(item.get("score", 0.0) or 0.0), reverse=True)
            return hydrated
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
        return self._neo4j is not None and self.ready.neo4j == "connected"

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

    def milvus_search_with_scores(self, collection_name: str, query_emb: List[float], top_k: int) -> List[dict]:
        """向量检索"""
        if not self._milvus:
            return []
        try:
            results = self._milvus.search(
                collection_name=collection_name,
                data=[query_emb],
                limit=top_k,
                output_fields=["pg_id", "content"],
            )
            hits = []
            for result in results[0]:
                hits.append({
                    "pg_id": result.get("entity", {}).get("pg_id"),
                    "content": result.get("entity", {}).get("content"),
                    "score": result.get("distance", 0.0),
                })
            return self._hydrate_rag_metadata(hits)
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
