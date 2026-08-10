# config — 配置管理（与主分支 Go 版字段对齐的 Python 配置骨架）
import logging
import os
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

# 项目根目录（final/）：本文件位于 final/config/config.py
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _has_real_secret(value: str) -> bool:
    normalized = (value or "").strip().lower()
    if not normalized:
        return False
    return not (
        normalized.startswith("your-")
        or normalized.startswith("${")
        or normalized in {"changeme", "placeholder"}
    )


def _env_int(name: str, current: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return current
    try:
        return int(value)
    except ValueError:
        logger.warning("忽略无效整数环境变量 %s=%r", name, value)
        return current


def _env_float(name: str, current: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return current
    try:
        return float(value)
    except ValueError:
        logger.warning("忽略无效浮点环境变量 %s=%r", name, value)
        return current


def _env_list(name: str, current: List[str]) -> List[str]:
    value = os.environ.get(name)
    if value is None:
        return current
    return [item.strip() for item in value.split(",") if item.strip()]


def _env_bool(name: str, current: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return current
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _apply_llm_provider_fallback(c: "APIConfig") -> None:
    """Reuse known provider env vars when AGI_LLM_* is not explicitly set."""
    if _has_real_secret(c.llm_api_key):
        return

    mimo_key = os.environ.get("MIMO_API_KEY", "")
    if _has_real_secret(mimo_key):
        c.llm_api_url = os.environ.get("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1").rstrip("/") + "/chat/completions"
        c.llm_api_key = mimo_key
        c.llm_model = os.environ.get("MIMO_MODEL", c.llm_model if _has_real_secret(c.llm_model) else "mimo-v2.5")
        return

    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if _has_real_secret(deepseek_key):
        c.llm_api_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
        c.llm_api_key = deepseek_key
        c.llm_model = os.environ.get(
            "DEEPSEEK_MODEL",
            c.llm_model if _has_real_secret(c.llm_model) else "deepseek-v4-flash",
        )


class APIConfig:
    """整合 Python 版主干能力的运行配置。"""

    def __init__(self):
        # API / 模型
        self.llm_api_url = ""
        self.llm_api_key = ""
        self.llm_model = ""
        self.llm_provider = ""
        self.llm_transport = "chat-completions"
        self.codex_cli_path = "/Applications/ChatGPT.app/Contents/Resources/codex"
        self.temperature = 0.7
        self.llm_timeout_s = 60
        self.llm_reasoning_effort = ""
        self.context_budget_enabled = True
        self.llm_context_window_tokens = 32768
        self.llm_reserved_output_tokens = 4096
        # Vision providers are capability-routed independently from text chat.
        self.vision_api_url = ""
        self.vision_api_key = ""
        self.vision_model = ""
        self.vision_provider = ""
        self.vision_provider_order: List[str] = ["primary", "mimo"]
        self.vision_timeout_s = 120
        self.vision_circuit_cooldown_s = 60
        self.vision_reasoning_effort = ""
        self.vision_stream: Optional[bool] = None
        self.mimo_api_url = "https://api.xiaomimimo.com/v1/chat/completions"
        self.mimo_api_key = ""
        self.mimo_vision_model = "mimo-v2.5"
        self.embedding_api_url = ""
        self.embedding_api_key = ""
        self.embedding_model = ""
        self.embedding_provider = ""
        self.embedding_model_path = ""
        self.embedding_device = "auto"
        self.embedding_batch_size = 8
        self.embedding_dim = 0

        # 基础设施
        self.milvus_host = ""
        self.milvus_port = 19530
        self.pg_host = ""
        self.pg_port = 5432
        self.pg_user = ""
        self.pg_password = ""
        self.pg_database = ""
        self.schema_mode = "bootstrap"
        self.internal_api_secret = ""
        self.es_addresses: List[str] = []
        self.es_username = ""
        self.es_password = ""
        self.kafka_brokers: List[str] = []
        self.kafka_topic = ""
        self.neo4j_enabled = False
        self.neo4j_uri = ""
        self.neo4j_user = ""
        self.neo4j_password = ""
        self.neo4j_max_hops = 2

        # RAG
        self.parent_chunk_size = 800
        self.parent_chunk_overlap = 100
        self.chunk_size = 200
        self.chunk_overlap = 50
        self.top_k = 3
        self.rrf_constant_k = 60
        self.semantic_weight = 0.7
        self.bm25_weight = 1.0
        self.kg_weight = 0.3
        self.kg_search_timeout_ms = 2000
        self.rag_fetch_multiplier = 5
        self.rag_candidate_max_n = 0
        self.rag_context_top_k = 8
        self.rag_neighbor_window = 1
        self.rag_max_context_chars = 12000
        self.rag_rewrite_enabled = False
        self.rag_rewrite_num_queries = 3
        self.rag_rewrite_timeout_ms = 3000
        self.rag_query_variants_enabled = False
        self.rag_query_variants_max = 3
        self.rag_query_routes_enabled = False
        self.rag_meta_tags_enabled = True
        self.rag_meta_tags_llm_enabled = False
        self.rag_meta_tags_llm_min_confidence = 0.55
        self.rag_meta_tags_max_queries = 2
        self.rag_meta_tags_boost_weight = 0.06
        self.rag_search_timeout_ms = 12000
        self.rag_generation_timeout_ms = 20000
        self.rag_generation_fallback_max_chars = 2400
        self.rag_answer_gate_enabled = True
        self.rag_answer_gate_top_k = 8
        self.rag_answer_gate_confidence_threshold = 0.22
        self.rag_answer_gate_min_term_coverage = 0.12
        self.rag_answer_gate_metadata_min = 3.0
        self.rag_answer_gate_direct_min = 2.0
        self.rag_worker_threads = 6
        self.rag_parallel_search_enabled = True
        self.rag_upload_boost_enabled = True
        self.rag_upload_boost_recent_docs = 3
        self.rag_upload_boost_weight = 4.0
        self.rag_upload_boost_max_chunks = 12
        self.rag_metadata_boost_enabled = False
        self.rag_metadata_boost_weight = 0.75
        self.rag_rerank_enabled = False
        self.rag_reranker_provider = "none"
        self.rag_reranker_model_id = "BAAI/bge-reranker-v2-m3"
        self.rag_reranker_model_path = ""
        self.rag_reranker_device = "auto"
        self.rag_reranker_batch_size = 4
        self.rag_reranker_candidate_top_k = 20
        self.rag_reranker_max_length = 512
        self.rag_reranker_input_mode = "raw"
        self.rag_reranker_input_neighbor_window = 0
        self.rag_reranker_query_mode = "original"
        self.rag_reranker_final_score_mode = "rerank_candidate_group_z"
        self.rag_reranker_candidate_score_weight = 0.1
        self.rag_reranker_group_score_mode = "source"
        self.rag_reranker_group_score_weight = 1.1
        self.rag_reranker_group_score_top_n = 2
        self.rag_reranker_metadata_score_weight = 0.5
        self.enable_hybrid_search = False
        self.rag_milvus_dim = 1024

        # Memory
        self.short_term_max_turns = 10
        self.long_term_top_k = 3
        self.memory_embedding_enabled = False
        self.memory_consolidation_similarity = 0.80
        self.memory_consolidation_dedup = 0.95
        self.memory_consolidation_ttl_days = 30
        self.memory_consolidation_decay_rate = 0.995
        self.memory_consolidation_min_import = 0.3
        self.memory_consolidation_trigger = 5
        self.conversation_summary_enabled = True
        self.conversation_summary_trigger_messages = 12
        self.conversation_summary_trigger_tokens = 3200
        self.conversation_summary_keep_recent_messages = 6
        self.conversation_summary_max_chars = 900
        self.llm_input_cost_per_million = 0.0
        self.llm_output_cost_per_million = 0.0
        self.embedding_cost_per_million_tokens = 0.0
        self.reranker_cost_per_1000_candidates = 0.0
        self.search_cost_per_request = 0.0
        self.web_authority_budget_enabled = False
        self.web_conditional_retry_enabled = False
        self.web_claim_guard_enabled = False
        self.web_source_cache_enabled = False
        self.web_source_cache_dir = os.path.join(PROJECT_ROOT, ".cache", "web-source")
        self.web_source_cache_dynamic_ttl_s = 120
        self.web_source_cache_static_ttl_s = 900

        # Harness / runtime
        self.max_retries = 3
        self.retry_delay_ms = 1000
        self.step_timeout_ms = 30000
        self.max_iterations = 10
        self.graph_replan_enabled = True
        self.graph_planner_enabled = True
        self.graph_replan_after_layer = False
        self.graph_max_replan = 2
        self.graph_readonly_resume_enabled = False
        self.graph_replan_on_failed = True
        self.graph_max_parallel = 2
        self.graph_race_timeout_ms = 30000
        self.graph_enable_racing = True
        self.intent_shadow_enabled = False
        self.intent_shadow_user_ids = []
        self.hybrid_intent_shadow_enabled = False
        self.hybrid_intent_shadow_timeout_s = 45
        self.hybrid_intent_shadow_max_pending = 4
        self.hybrid_intent_shadow_max_completion_tokens = 2048
        self.run_shadow_write_enabled = False
        self.run_lease_seconds = 30
        self.run_heartbeat_interval_seconds = 5
        self.background_runs_enabled = False
        self.background_run_workers = 1
        self.file_workspace_enabled = False
        self.file_workspace_root = os.path.join(PROJECT_ROOT, "data", "workspace")
        self.file_workspace_cleanup_enabled = False
        self.file_workspace_retention_days = 30
        self.document_ingest_worker_enabled = False
        self.document_ingest_workers = 1
        self.document_ingest_lease_seconds = 30
        self.document_ingest_heartbeat_interval_seconds = 1
        self.research_report_worker_enabled = False
        self.research_report_workers = 1
        self.research_report_lease_seconds = 60
        self.research_report_heartbeat_interval_seconds = 1
        self.paper_reproduction_worker_enabled = False
        self.paper_reproduction_workers = 1
        self.paper_reproduction_lease_seconds = 120
        self.paper_reproduction_heartbeat_interval_seconds = 1
        self.sandbox_task_worker_enabled = False
        self.sandbox_task_workers = 1
        self.sandbox_task_lease_seconds = 30
        self.sandbox_task_heartbeat_interval_seconds = 1

        # Sandbox
        self.sandbox_backend = "disabled"
        self.sandbox_image = "python:3.11-alpine"
        self.sandbox_timeout_s = 10
        self.sandbox_max_output = 4000
        self.sandbox_memory_mb = 128
        self.sandbox_cpu_percent = 50
        self.sandbox_max_pids = 64
        self.sandbox_network_disabled = True
        self.sandbox_read_only_rootfs = True
        self.sandbox_allow_unsafe_local = False

        # Search
        self.search_api_key = ""
        self.search_api_keys: List[str] = []
        self.search_api_url = ""

        # SkillHub
        self.skillhub_enabled = True
        self.skillhub_data_dir = os.path.join(PROJECT_ROOT, "data", "skillhub")

        # Server
        self.server_port = "8080"
        self.cors_origins: List[str] = []
        self.deployment_env = "development"
        self.auth_required = False
        self.upload_max_mb = 20
        self.user_daily_upload_mb = 100
        self.artifact_max_download_mb = 50
        self.chat_rate_limit_per_minute = 60
        self.user_daily_input_tokens = 1_000_000
        self.user_daily_output_tokens = 250_000

    def is_real_llm(self) -> bool:
        return _has_real_secret(self.llm_api_key)

    def is_real_embedding(self) -> bool:
        return self.embedding_provider == "local" or _has_real_secret(self.embedding_api_key)

    def pg_dsn(self) -> str:
        return f"postgres://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/{self.pg_database}?sslmode=disable"

    def milvus_addr(self) -> str:
        return f"{self.milvus_host}:{self.milvus_port}"


def _read_yaml(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("读取 %s 失败，使用默认值: %s", path, e)
        return {}


def _resolve_config_path(explicit: Optional[str]) -> str:
    """按优先级找 config.yaml：参数 > 环境变量 > 项目根 > cwd。"""
    candidates = []
    if explicit:
        candidates.append(explicit)
    env = os.environ.get("AGI_CONFIG")
    if env:
        candidates.append(env)
    candidates.append(os.path.join(PROJECT_ROOT, "config", "config.yaml"))
    candidates.append("config/config.yaml")
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return candidates[-1]


def default_config(config_path: Optional[str] = None) -> APIConfig:
    """从 config.yaml 加载配置（路径与 cwd 解耦）。"""
    c = APIConfig()
    path = _resolve_config_path(config_path)
    data = _read_yaml(path)

    if llm := data.get("llm"):
        c.llm_api_url = llm.get("api_url", "")
        c.llm_api_key = llm.get("api_key", "")
        c.llm_model = llm.get("model", "")
        c.temperature = llm.get("temperature", 0.7)
        c.llm_timeout_s = llm.get("timeout_s", c.llm_timeout_s)
        c.llm_reasoning_effort = str(llm.get("reasoning_effort", c.llm_reasoning_effort) or "")
        c.context_budget_enabled = bool(llm.get("context_budget_enabled", c.context_budget_enabled))
        c.llm_context_window_tokens = int(
            llm.get("context_window_tokens", c.llm_context_window_tokens)
        )
        c.llm_reserved_output_tokens = int(
            llm.get("reserved_output_tokens", c.llm_reserved_output_tokens)
        )

    if vision := data.get("vision"):
        c.vision_api_url = str(vision.get("api_url", c.vision_api_url) or "")
        c.vision_api_key = str(vision.get("api_key", c.vision_api_key) or "")
        c.vision_model = str(vision.get("model", c.vision_model) or "")
        c.vision_provider = str(vision.get("provider", c.vision_provider) or "")
        raw_order = vision.get("provider_order", c.vision_provider_order)
        if isinstance(raw_order, str):
            c.vision_provider_order = [item.strip() for item in raw_order.split(",") if item.strip()]
        elif isinstance(raw_order, list):
            c.vision_provider_order = [str(item).strip() for item in raw_order if str(item).strip()]
        c.vision_timeout_s = int(vision.get("timeout_s", c.vision_timeout_s) or c.vision_timeout_s)
        c.vision_circuit_cooldown_s = int(
            vision.get("circuit_cooldown_s", c.vision_circuit_cooldown_s)
            or c.vision_circuit_cooldown_s
        )
        c.vision_reasoning_effort = str(
            vision.get("reasoning_effort", c.vision_reasoning_effort) or ""
        )
        if "stream" in vision:
            c.vision_stream = bool(vision.get("stream"))

    if emb := data.get("embedding"):
        c.embedding_api_url = emb.get("api_url", "")
        c.embedding_api_key = emb.get("api_key", "")
        c.embedding_model = emb.get("model", "")
        c.embedding_provider = emb.get("provider", "")
        c.embedding_model_path = emb.get("model_path", "")
        c.embedding_device = emb.get("device", "auto")
        c.embedding_batch_size = emb.get("batch_size", 8)
        c.embedding_dim = emb.get("dim", 0)

    if milvus := data.get("milvus"):
        c.milvus_host = milvus.get("host", "")
        c.milvus_port = milvus.get("port", 19530)

    if pg := data.get("postgres"):
        c.pg_host = pg.get("host", "")
        c.pg_port = pg.get("port", 5432)
        c.pg_user = pg.get("user", "")
        c.pg_password = pg.get("password", "")
        c.pg_database = pg.get("database", "")

    if es := data.get("elasticsearch"):
        c.es_addresses = es.get("addresses", [])
        c.es_username = es.get("username", "")
        c.es_password = es.get("password", "")

    if kafka := data.get("kafka"):
        c.kafka_brokers = kafka.get("brokers", [])
        c.kafka_topic = kafka.get("topic", "")

    if neo4j := data.get("neo4j"):
        c.neo4j_enabled = bool(neo4j.get("enabled", False))
        c.neo4j_uri = neo4j.get("uri", "")
        c.neo4j_user = neo4j.get("user", "")
        c.neo4j_password = neo4j.get("password", "")
        c.neo4j_max_hops = neo4j.get("max_hops", 2)

    if rag := data.get("rag"):
        c.parent_chunk_size = rag.get("parent_chunk_size", 800)
        c.parent_chunk_overlap = rag.get("parent_chunk_overlap", 100)
        c.chunk_size = rag.get("chunk_size", 200)
        c.chunk_overlap = rag.get("chunk_overlap", 50)
        c.top_k = rag.get("top_k", 3)
        c.rrf_constant_k = rag.get("rrf_constant_k", 60)
        c.semantic_weight = rag.get("semantic_weight", 0.7)
        c.bm25_weight = rag.get("bm25_weight", 1.0)
        c.kg_weight = rag.get("kg_weight", 0.3)
        c.kg_search_timeout_ms = rag.get("kg_search_timeout_ms", 2000)
        c.rag_fetch_multiplier = rag.get("fetch_multiplier", 5)
        c.rag_candidate_max_n = rag.get("candidate_max_n", 0)
        c.rag_context_top_k = rag.get("context_top_k", 8)
        c.rag_neighbor_window = rag.get("neighbor_window", 1)
        c.rag_max_context_chars = rag.get("max_context_chars", 12000)
        rewrite = rag.get("rewrite", {}) or {}
        c.rag_rewrite_enabled = bool(rewrite.get("enabled", False))
        c.rag_rewrite_num_queries = rewrite.get("num_queries", 3)
        c.rag_rewrite_timeout_ms = rewrite.get("timeout_ms", 3000)
        variants = rag.get("query_variants", {}) or {}
        c.rag_query_variants_enabled = bool(variants.get("enabled", False))
        c.rag_query_variants_max = variants.get("max_variants", 3)
        c.rag_query_routes_enabled = bool(variants.get("routes_enabled", False))
        meta_tags = rag.get("meta_tags", {}) or {}
        c.rag_meta_tags_enabled = bool(meta_tags.get("enabled", True))
        c.rag_meta_tags_llm_enabled = bool(meta_tags.get("llm_enabled", False))
        c.rag_meta_tags_llm_min_confidence = meta_tags.get("llm_min_confidence", 0.55)
        c.rag_meta_tags_max_queries = meta_tags.get("max_queries", 2)
        c.rag_meta_tags_boost_weight = meta_tags.get("boost_weight", 0.06)
        c.rag_search_timeout_ms = rag.get("search_timeout_ms", 12000)
        c.rag_generation_timeout_ms = rag.get("generation_timeout_ms", 20000)
        c.rag_generation_fallback_max_chars = rag.get("generation_fallback_max_chars", 2400)
        answer_gate = rag.get("answer_gate", {}) or {}
        c.rag_answer_gate_enabled = bool(answer_gate.get("enabled", True))
        c.rag_answer_gate_top_k = answer_gate.get("top_k", 8)
        c.rag_answer_gate_confidence_threshold = answer_gate.get("confidence_threshold", 0.22)
        c.rag_answer_gate_min_term_coverage = answer_gate.get("min_term_coverage", 0.12)
        c.rag_answer_gate_metadata_min = answer_gate.get("metadata_min", 3.0)
        c.rag_answer_gate_direct_min = answer_gate.get("direct_min", 2.0)
        c.rag_worker_threads = rag.get("worker_threads", 6)
        c.rag_parallel_search_enabled = bool(rag.get("parallel_search_enabled", True))
        upload_boost = rag.get("upload_boost", {}) or {}
        c.rag_upload_boost_enabled = bool(upload_boost.get("enabled", True))
        c.rag_upload_boost_recent_docs = upload_boost.get("recent_docs", 3)
        c.rag_upload_boost_weight = upload_boost.get("weight", 4.0)
        c.rag_upload_boost_max_chunks = upload_boost.get("max_chunks", 12)
        metadata_boost = rag.get("metadata_boost", {}) or {}
        c.rag_metadata_boost_enabled = bool(metadata_boost.get("enabled", False))
        c.rag_metadata_boost_weight = metadata_boost.get("weight", 0.75)
        c.rag_rerank_enabled = rag.get("rerank_enabled", False)
        c.rag_reranker_provider = rag.get("reranker_provider", "none")
        c.rag_reranker_model_id = rag.get("reranker_model_id", "BAAI/bge-reranker-v2-m3")
        c.rag_reranker_model_path = rag.get("reranker_model_path", "")
        c.rag_reranker_device = rag.get("reranker_device", "auto")
        c.rag_reranker_batch_size = rag.get("reranker_batch_size", 4)
        c.rag_reranker_candidate_top_k = rag.get("reranker_candidate_top_k", 20)
        c.rag_reranker_max_length = rag.get("reranker_max_length", 512)
        c.rag_reranker_input_mode = rag.get("reranker_input_mode", "raw")
        c.rag_reranker_input_neighbor_window = rag.get("reranker_input_neighbor_window", 0)
        c.rag_reranker_query_mode = rag.get("reranker_query_mode", "original")
        c.rag_reranker_final_score_mode = rag.get("reranker_final_score_mode", "rerank_candidate_group_z")
        c.rag_reranker_candidate_score_weight = rag.get("reranker_candidate_score_weight", 0.1)
        c.rag_reranker_group_score_mode = rag.get("reranker_group_score_mode", "source")
        c.rag_reranker_group_score_weight = rag.get("reranker_group_score_weight", 1.1)
        c.rag_reranker_group_score_top_n = rag.get("reranker_group_score_top_n", 2)
        c.rag_reranker_metadata_score_weight = rag.get("reranker_metadata_score_weight", 0.5)
        c.enable_hybrid_search = rag.get("enable_hybrid_search", False)
        c.rag_milvus_dim = rag.get("rag_milvus_dim", 1024)

    if memory := data.get("memory"):
        c.short_term_max_turns = memory.get("short_term_max_turns", 10)
        c.long_term_top_k = memory.get("long_term_top_k", 3)
        c.memory_embedding_enabled = bool(memory.get("embedding_enabled", False))
        cons = memory.get("consolidation", {})
        c.memory_consolidation_similarity = cons.get("similarity_threshold", 0.80)
        c.memory_consolidation_dedup = cons.get("dedup_threshold", 0.95)
        c.memory_consolidation_ttl_days = cons.get("ttl_days", 30)
        c.memory_consolidation_decay_rate = cons.get("decay_rate", 0.995)
        c.memory_consolidation_min_import = cons.get("min_importance", 0.3)
        c.memory_consolidation_trigger = cons.get("trigger_interval", 5)
        summary = memory.get("conversation_summary", {})
        c.conversation_summary_enabled = bool(summary.get("enabled", True))
        c.conversation_summary_trigger_messages = summary.get("trigger_messages", 12)
        c.conversation_summary_trigger_tokens = summary.get("trigger_tokens", 3200)
        c.conversation_summary_keep_recent_messages = summary.get("keep_recent_messages", 6)
        c.conversation_summary_max_chars = summary.get("max_chars", 900)

    if observability := data.get("observability"):
        c.llm_input_cost_per_million = float(observability.get("llm_input_cost_per_million", 0.0) or 0.0)
        c.llm_output_cost_per_million = float(observability.get("llm_output_cost_per_million", 0.0) or 0.0)

    if harness := data.get("harness"):
        c.max_retries = harness.get("max_retries", 3)
        c.retry_delay_ms = harness.get("retry_delay_ms", 1000)
        c.step_timeout_ms = harness.get("step_timeout_ms", 30000)
        c.max_iterations = harness.get("max_iterations", 10)

    if graph_runtime := data.get("graph_runtime"):
        c.graph_planner_enabled = bool(graph_runtime.get("planner_enabled", c.graph_planner_enabled))
        c.graph_replan_after_layer = bool(graph_runtime.get("replan_after_layer", c.graph_replan_after_layer))
        c.graph_replan_enabled = bool(graph_runtime.get("replan_enabled", c.graph_replan_enabled))
        c.graph_max_replan = graph_runtime.get("max_replan", c.graph_max_replan)
        c.graph_replan_on_failed = bool(graph_runtime.get("replan_on_failed", c.graph_replan_on_failed))
        c.graph_max_parallel = graph_runtime.get("max_parallel", c.graph_max_parallel)
        c.graph_race_timeout_ms = graph_runtime.get("race_timeout_ms", c.graph_race_timeout_ms)
        c.graph_enable_racing = bool(graph_runtime.get("enable_racing", c.graph_enable_racing))
        c.graph_readonly_resume_enabled = bool(graph_runtime.get("readonly_resume_enabled", c.graph_readonly_resume_enabled))
        c.run_lease_seconds = graph_runtime.get("run_lease_seconds", c.run_lease_seconds)
        c.run_heartbeat_interval_seconds = graph_runtime.get(
            "run_heartbeat_interval_seconds",
            c.run_heartbeat_interval_seconds,
        )

    if sandbox := data.get("sandbox"):
        c.sandbox_backend = sandbox.get("backend", c.sandbox_backend)
        c.sandbox_image = sandbox.get("image", c.sandbox_image)
        c.sandbox_timeout_s = sandbox.get("timeout_s", c.sandbox_timeout_s)
        c.sandbox_max_output = sandbox.get("max_output", c.sandbox_max_output)
        c.sandbox_memory_mb = sandbox.get("memory_mb", c.sandbox_memory_mb)
        c.sandbox_cpu_percent = sandbox.get("cpu_percent", c.sandbox_cpu_percent)
        c.sandbox_max_pids = sandbox.get("max_pids", c.sandbox_max_pids)
        c.sandbox_network_disabled = bool(sandbox.get("network_disabled", c.sandbox_network_disabled))
        c.sandbox_read_only_rootfs = bool(sandbox.get("read_only_rootfs", c.sandbox_read_only_rootfs))
        c.sandbox_allow_unsafe_local = bool(sandbox.get("allow_unsafe_local", c.sandbox_allow_unsafe_local))

    if search := data.get("search"):
        c.search_api_key = search.get("api_key", "")
        raw_search_keys = search.get("api_keys", []) or []
        if isinstance(raw_search_keys, str):
            c.search_api_keys = [item.strip() for item in raw_search_keys.split(",") if item.strip()]
        else:
            c.search_api_keys = [str(item).strip() for item in raw_search_keys if str(item).strip()]
        c.search_api_url = search.get("api_url", "")
        c.web_source_cache_enabled = bool(search.get("source_cache_enabled", c.web_source_cache_enabled))
        c.web_source_cache_dir = str(search.get("source_cache_dir", c.web_source_cache_dir) or "")
        c.web_source_cache_dynamic_ttl_s = int(
            search.get("source_cache_dynamic_ttl_s", c.web_source_cache_dynamic_ttl_s)
        )
        c.web_source_cache_static_ttl_s = int(
            search.get("source_cache_static_ttl_s", c.web_source_cache_static_ttl_s)
        )

    if skillhub := data.get("skillhub"):
        c.skillhub_enabled = bool(skillhub.get("enabled", c.skillhub_enabled))
        c.skillhub_data_dir = skillhub.get("data_dir", c.skillhub_data_dir)

    if server := data.get("server"):
        c.server_port = server.get("port", "8080")
        c.cors_origins = server.get("cors_origins", []) or []
        c.deployment_env = str(server.get("deployment_env", c.deployment_env) or c.deployment_env).lower()
        c.auth_required = bool(server.get("auth_required", c.auth_required))
        c.upload_max_mb = int(server.get("upload_max_mb", c.upload_max_mb))
        c.user_daily_upload_mb = int(server.get("user_daily_upload_mb", c.user_daily_upload_mb))
        c.artifact_max_download_mb = int(server.get("artifact_max_download_mb", c.artifact_max_download_mb))
        c.chat_rate_limit_per_minute = int(server.get("chat_rate_limit_per_minute", c.chat_rate_limit_per_minute))
        c.user_daily_input_tokens = int(server.get("user_daily_input_tokens", c.user_daily_input_tokens))
        c.user_daily_output_tokens = int(server.get("user_daily_output_tokens", c.user_daily_output_tokens))

    # 容器和部署环境通过环境变量覆盖文件配置，避免在镜像中写死服务地址和密钥。
    c.llm_api_url = os.environ.get("AGI_LLM_API_URL", c.llm_api_url)
    c.llm_api_key = os.environ.get("AGI_LLM_API_KEY", c.llm_api_key)
    c.llm_model = os.environ.get("AGI_LLM_MODEL", c.llm_model)
    c.llm_provider = os.environ.get("AGI_LLM_PROVIDER", c.llm_provider)
    c.llm_transport = os.environ.get("AGI_LLM_TRANSPORT", c.llm_transport)
    c.codex_cli_path = os.environ.get("AGI_CODEX_CLI_PATH", c.codex_cli_path)
    c.llm_timeout_s = _env_int("AGI_LLM_TIMEOUT_S", c.llm_timeout_s)
    c.llm_reasoning_effort = os.environ.get("AGI_LLM_REASONING_EFFORT", c.llm_reasoning_effort)
    c.context_budget_enabled = _env_bool(
        "AGI_CONTEXT_BUDGET_ENABLED", c.context_budget_enabled,
    )
    c.llm_context_window_tokens = _env_int(
        "AGI_LLM_CONTEXT_WINDOW_TOKENS", c.llm_context_window_tokens,
    )
    c.llm_reserved_output_tokens = _env_int(
        "AGI_LLM_RESERVED_OUTPUT_TOKENS", c.llm_reserved_output_tokens,
    )
    _apply_llm_provider_fallback(c)
    mimo_base_url = (
        os.environ.get("MIMO_BASE_URL")
        or c.mimo_api_url
        or "https://api.xiaomimimo.com/v1"
    ).rstrip("/")
    c.mimo_api_url = (
        mimo_base_url
        if mimo_base_url.endswith("/chat/completions")
        else f"{mimo_base_url}/chat/completions"
    )
    c.mimo_api_key = os.environ.get("MIMO_API_KEY", c.mimo_api_key)
    c.mimo_vision_model = os.environ.get("MIMO_VISION_MODEL", c.mimo_vision_model)
    c.vision_api_url = os.environ.get("AGI_VISION_API_URL", c.vision_api_url) or c.llm_api_url
    c.vision_api_key = os.environ.get("AGI_VISION_API_KEY", c.vision_api_key) or c.llm_api_key
    c.vision_model = os.environ.get("AGI_VISION_MODEL", c.vision_model) or c.llm_model
    c.vision_provider = os.environ.get("AGI_VISION_PROVIDER", c.vision_provider) or c.llm_provider
    c.vision_provider_order = _env_list(
        "AGI_VISION_PROVIDER_ORDER", c.vision_provider_order,
    )
    c.vision_timeout_s = _env_int("AGI_VISION_TIMEOUT_S", c.vision_timeout_s)
    c.vision_circuit_cooldown_s = _env_int(
        "AGI_VISION_CIRCUIT_COOLDOWN_S", c.vision_circuit_cooldown_s,
    )
    c.vision_reasoning_effort = os.environ.get(
        "AGI_VISION_REASONING_EFFORT", c.vision_reasoning_effort,
    ) or c.llm_reasoning_effort
    if "AGI_VISION_STREAM" in os.environ:
        c.vision_stream = _env_bool("AGI_VISION_STREAM", bool(c.vision_stream))
    c.llm_input_cost_per_million = _env_float("AGI_LLM_INPUT_COST_PER_MILLION", c.llm_input_cost_per_million)
    c.llm_output_cost_per_million = _env_float("AGI_LLM_OUTPUT_COST_PER_MILLION", c.llm_output_cost_per_million)
    c.embedding_cost_per_million_tokens = _env_float("AGI_EMBEDDING_COST_PER_MILLION_TOKENS", c.embedding_cost_per_million_tokens)
    c.reranker_cost_per_1000_candidates = _env_float("AGI_RERANKER_COST_PER_1000_CANDIDATES", c.reranker_cost_per_1000_candidates)
    c.search_cost_per_request = _env_float("AGI_SEARCH_COST_PER_REQUEST", c.search_cost_per_request)
    c.web_authority_budget_enabled = _env_bool(
        "AGI_WEB_AUTHORITY_BUDGET_ENABLED", c.web_authority_budget_enabled,
    )
    c.web_conditional_retry_enabled = _env_bool(
        "AGI_WEB_CONDITIONAL_RETRY_ENABLED", c.web_conditional_retry_enabled,
    )
    c.web_claim_guard_enabled = _env_bool(
        "AGI_WEB_CLAIM_GUARD_ENABLED", c.web_claim_guard_enabled,
    )
    c.web_source_cache_enabled = _env_bool(
        "AGI_WEB_SOURCE_CACHE_ENABLED", c.web_source_cache_enabled,
    )
    c.web_source_cache_dir = os.environ.get("AGI_WEB_SOURCE_CACHE_DIR", c.web_source_cache_dir)
    c.web_source_cache_dynamic_ttl_s = _env_int(
        "AGI_WEB_SOURCE_CACHE_DYNAMIC_TTL_S", c.web_source_cache_dynamic_ttl_s,
    )
    c.web_source_cache_static_ttl_s = _env_int(
        "AGI_WEB_SOURCE_CACHE_STATIC_TTL_S", c.web_source_cache_static_ttl_s,
    )
    c.embedding_api_url = os.environ.get("AGI_EMBEDDING_API_URL", c.embedding_api_url)
    c.embedding_api_key = os.environ.get("AGI_EMBEDDING_API_KEY", c.embedding_api_key)
    c.embedding_model = os.environ.get("AGI_EMBEDDING_MODEL", c.embedding_model)
    c.embedding_provider = os.environ.get("AGI_EMBEDDING_PROVIDER", c.embedding_provider)
    c.embedding_model_path = os.environ.get("AGI_EMBEDDING_MODEL_PATH", c.embedding_model_path)
    c.embedding_device = os.environ.get("AGI_EMBEDDING_DEVICE", c.embedding_device)
    c.embedding_batch_size = _env_int("AGI_EMBEDDING_BATCH_SIZE", c.embedding_batch_size)
    c.embedding_dim = _env_int("AGI_EMBEDDING_DIM", c.embedding_dim)

    c.milvus_host = os.environ.get("AGI_MILVUS_HOST", c.milvus_host)
    c.milvus_port = _env_int("AGI_MILVUS_PORT", c.milvus_port)
    c.pg_host = os.environ.get("AGI_PG_HOST", c.pg_host)
    c.pg_port = _env_int("AGI_PG_PORT", c.pg_port)
    c.pg_user = os.environ.get("AGI_PG_USER", c.pg_user)
    c.pg_password = os.environ.get("AGI_PG_PASSWORD", c.pg_password)
    c.pg_database = os.environ.get("AGI_PG_DATABASE", c.pg_database)
    c.schema_mode = os.environ.get("GEWU_SCHEMA_MODE", c.schema_mode).strip().lower()
    if c.schema_mode not in {"bootstrap", "validate", "disabled"}:
        raise ValueError(
            "GEWU_SCHEMA_MODE must be one of bootstrap, validate, disabled"
        )
    c.internal_api_secret = os.environ.get(
        "GEWU_INTERNAL_API_SECRET", c.internal_api_secret
    ).strip()
    if c.internal_api_secret and len(c.internal_api_secret.encode("utf-8")) < 32:
        raise ValueError("GEWU_INTERNAL_API_SECRET must contain at least 32 bytes")
    c.es_addresses = _env_list("AGI_ES_ADDRESSES", c.es_addresses)
    c.es_username = os.environ.get("AGI_ES_USERNAME", c.es_username)
    c.es_password = os.environ.get("AGI_ES_PASSWORD", c.es_password)
    c.kafka_brokers = _env_list("AGI_KAFKA_BROKERS", c.kafka_brokers)
    c.neo4j_enabled = _env_bool("AGI_NEO4J_ENABLED", c.neo4j_enabled)
    c.neo4j_uri = os.environ.get("AGI_NEO4J_URI", c.neo4j_uri)
    c.neo4j_user = os.environ.get("AGI_NEO4J_USER", c.neo4j_user)
    c.neo4j_password = os.environ.get("AGI_NEO4J_PASSWORD", c.neo4j_password)
    c.neo4j_max_hops = _env_int("AGI_NEO4J_MAX_HOPS", c.neo4j_max_hops)
    if "AGI_SEARCH_API_KEYS" in os.environ:
        c.search_api_keys = _env_list("AGI_SEARCH_API_KEYS", c.search_api_keys)
    elif "TAVILY_API_KEYS" in os.environ:
        c.search_api_keys = _env_list("TAVILY_API_KEYS", c.search_api_keys)
    c.search_api_key = os.environ.get("AGI_SEARCH_API_KEY", os.environ.get("TAVILY_API_KEY", c.search_api_key))
    c.search_api_url = os.environ.get("AGI_SEARCH_API_URL", os.environ.get("TAVILY_API_URL", c.search_api_url))
    c.skillhub_enabled = _env_bool("AGI_SKILLHUB_ENABLED", c.skillhub_enabled)
    c.skillhub_data_dir = os.environ.get("AGI_SKILLHUB_DATA_DIR", c.skillhub_data_dir)
    c.server_port = os.environ.get("AGI_SERVER_PORT", str(c.server_port))
    c.deployment_env = os.environ.get("AGI_DEPLOYMENT_ENV", c.deployment_env).strip().lower()
    c.auth_required = _env_bool("AGI_AUTH_REQUIRED", c.auth_required or c.deployment_env == "production")
    c.upload_max_mb = _env_int("AGI_UPLOAD_MAX_MB", c.upload_max_mb)
    c.user_daily_upload_mb = _env_int("AGI_USER_DAILY_UPLOAD_MB", c.user_daily_upload_mb)
    c.artifact_max_download_mb = _env_int("AGI_ARTIFACT_MAX_DOWNLOAD_MB", c.artifact_max_download_mb)
    c.chat_rate_limit_per_minute = _env_int("AGI_CHAT_RATE_LIMIT_PER_MINUTE", c.chat_rate_limit_per_minute)
    c.user_daily_input_tokens = _env_int("AGI_USER_DAILY_INPUT_TOKENS", c.user_daily_input_tokens)
    c.user_daily_output_tokens = _env_int("AGI_USER_DAILY_OUTPUT_TOKENS", c.user_daily_output_tokens)
    c.cors_origins = _env_list("AGI_CORS_ORIGINS", c.cors_origins)
    c.sandbox_backend = os.environ.get("AGI_SANDBOX_BACKEND", c.sandbox_backend)
    c.sandbox_image = os.environ.get("AGI_SANDBOX_IMAGE", c.sandbox_image)
    c.sandbox_timeout_s = _env_int("AGI_SANDBOX_TIMEOUT_S", c.sandbox_timeout_s)
    c.sandbox_max_output = _env_int("AGI_SANDBOX_MAX_OUTPUT", c.sandbox_max_output)
    c.sandbox_memory_mb = _env_int("AGI_SANDBOX_MEMORY_MB", c.sandbox_memory_mb)
    c.sandbox_cpu_percent = _env_int("AGI_SANDBOX_CPU_PERCENT", c.sandbox_cpu_percent)
    c.sandbox_max_pids = _env_int("AGI_SANDBOX_MAX_PIDS", c.sandbox_max_pids)
    c.sandbox_network_disabled = _env_bool("AGI_SANDBOX_NETWORK_DISABLED", c.sandbox_network_disabled)
    c.sandbox_read_only_rootfs = _env_bool("AGI_SANDBOX_READ_ONLY_ROOTFS", c.sandbox_read_only_rootfs)
    c.sandbox_allow_unsafe_local = _env_bool("AGI_SANDBOX_ALLOW_UNSAFE_LOCAL", c.sandbox_allow_unsafe_local)
    c.graph_replan_enabled = _env_bool("AGI_GRAPH_REPLAN_ENABLED", c.graph_replan_enabled)
    c.graph_planner_enabled = _env_bool("AGI_GRAPH_PLANNER_ENABLED", c.graph_planner_enabled)
    c.graph_replan_after_layer = _env_bool("AGI_GRAPH_REPLAN_AFTER_LAYER", c.graph_replan_after_layer)
    c.graph_max_replan = _env_int("AGI_GRAPH_MAX_REPLAN", c.graph_max_replan)
    c.graph_replan_on_failed = _env_bool("AGI_GRAPH_REPLAN_ON_FAILED", c.graph_replan_on_failed)
    c.graph_max_parallel = _env_int("AGI_GRAPH_MAX_PARALLEL", c.graph_max_parallel)
    c.graph_race_timeout_ms = _env_int("AGI_GRAPH_RACE_TIMEOUT_MS", c.graph_race_timeout_ms)
    c.graph_enable_racing = _env_bool("AGI_GRAPH_ENABLE_RACING", c.graph_enable_racing)
    c.graph_readonly_resume_enabled = _env_bool("AGI_GRAPH_READONLY_RESUME_ENABLED", c.graph_readonly_resume_enabled)
    c.intent_shadow_enabled = _env_bool("AGI_INTENT_SHADOW_ENABLED", c.intent_shadow_enabled)
    c.intent_shadow_user_ids = _env_list("AGI_INTENT_SHADOW_USER_IDS", c.intent_shadow_user_ids)
    c.hybrid_intent_shadow_enabled = _env_bool(
        "AGI_HYBRID_INTENT_SHADOW_ENABLED", c.hybrid_intent_shadow_enabled,
    )
    c.hybrid_intent_shadow_timeout_s = _env_int(
        "AGI_HYBRID_INTENT_SHADOW_TIMEOUT_S", c.hybrid_intent_shadow_timeout_s,
    )
    c.hybrid_intent_shadow_max_pending = _env_int(
        "AGI_HYBRID_INTENT_SHADOW_MAX_PENDING", c.hybrid_intent_shadow_max_pending,
    )
    c.hybrid_intent_shadow_max_completion_tokens = _env_int(
        "AGI_HYBRID_INTENT_SHADOW_MAX_COMPLETION_TOKENS",
        c.hybrid_intent_shadow_max_completion_tokens,
    )
    c.run_shadow_write_enabled = _env_bool("AGI_RUN_SHADOW_WRITE", c.run_shadow_write_enabled)
    c.run_lease_seconds = _env_int("AGI_RUN_LEASE_SECONDS", c.run_lease_seconds)
    c.run_heartbeat_interval_seconds = _env_int(
        "AGI_RUN_HEARTBEAT_INTERVAL_SECONDS",
        c.run_heartbeat_interval_seconds,
    )
    c.background_runs_enabled = _env_bool("AGI_BACKGROUND_RUNS_ENABLED", c.background_runs_enabled)
    c.background_run_workers = _env_int("AGI_BACKGROUND_RUN_WORKERS", c.background_run_workers)
    c.file_workspace_enabled = _env_bool("AGI_FILE_WORKSPACE_ENABLED", c.file_workspace_enabled)
    c.file_workspace_root = os.environ.get("AGI_FILE_WORKSPACE_ROOT", c.file_workspace_root)
    c.file_workspace_cleanup_enabled = _env_bool(
        "AGI_FILE_WORKSPACE_CLEANUP_ENABLED", c.file_workspace_cleanup_enabled,
    )
    c.file_workspace_retention_days = _env_int(
        "AGI_FILE_WORKSPACE_RETENTION_DAYS", c.file_workspace_retention_days,
    )
    c.document_ingest_worker_enabled = _env_bool(
        "AGI_DOCUMENT_INGEST_WORKER_ENABLED", c.document_ingest_worker_enabled,
    )
    c.document_ingest_workers = _env_int("AGI_DOCUMENT_INGEST_WORKERS", c.document_ingest_workers)
    c.document_ingest_lease_seconds = _env_int(
        "AGI_DOCUMENT_INGEST_LEASE_SECONDS", c.document_ingest_lease_seconds,
    )
    c.document_ingest_heartbeat_interval_seconds = _env_int(
        "AGI_DOCUMENT_INGEST_HEARTBEAT_INTERVAL_SECONDS",
        c.document_ingest_heartbeat_interval_seconds,
    )
    c.research_report_worker_enabled = _env_bool(
        "AGI_RESEARCH_REPORT_WORKER_ENABLED", c.research_report_worker_enabled,
    )
    c.research_report_workers = _env_int("AGI_RESEARCH_REPORT_WORKERS", c.research_report_workers)
    c.research_report_lease_seconds = _env_int(
        "AGI_RESEARCH_REPORT_LEASE_SECONDS", c.research_report_lease_seconds,
    )
    c.research_report_heartbeat_interval_seconds = _env_int(
        "AGI_RESEARCH_REPORT_HEARTBEAT_INTERVAL_SECONDS",
        c.research_report_heartbeat_interval_seconds,
    )
    c.paper_reproduction_worker_enabled = _env_bool(
        "AGI_PAPER_REPRODUCTION_WORKER_ENABLED",
        c.paper_reproduction_worker_enabled,
    )
    c.paper_reproduction_workers = _env_int(
        "AGI_PAPER_REPRODUCTION_WORKERS", c.paper_reproduction_workers,
    )
    c.paper_reproduction_lease_seconds = _env_int(
        "AGI_PAPER_REPRODUCTION_LEASE_SECONDS",
        c.paper_reproduction_lease_seconds,
    )
    c.paper_reproduction_heartbeat_interval_seconds = _env_int(
        "AGI_PAPER_REPRODUCTION_HEARTBEAT_INTERVAL_SECONDS",
        c.paper_reproduction_heartbeat_interval_seconds,
    )
    c.sandbox_task_worker_enabled = _env_bool(
        "AGI_SANDBOX_TASK_WORKER_ENABLED", c.sandbox_task_worker_enabled,
    )
    c.sandbox_task_workers = _env_int("AGI_SANDBOX_TASK_WORKERS", c.sandbox_task_workers)
    c.sandbox_task_lease_seconds = _env_int(
        "AGI_SANDBOX_TASK_LEASE_SECONDS", c.sandbox_task_lease_seconds,
    )
    c.sandbox_task_heartbeat_interval_seconds = _env_int(
        "AGI_SANDBOX_TASK_HEARTBEAT_INTERVAL_SECONDS",
        c.sandbox_task_heartbeat_interval_seconds,
    )
    c.rag_rewrite_enabled = _env_bool("AGI_RAG_REWRITE_ENABLED", c.rag_rewrite_enabled)
    c.rag_rewrite_num_queries = _env_int("AGI_RAG_REWRITE_NUM_QUERIES", c.rag_rewrite_num_queries)
    c.rag_rewrite_timeout_ms = _env_int("AGI_RAG_REWRITE_TIMEOUT_MS", c.rag_rewrite_timeout_ms)
    c.rag_query_variants_enabled = _env_bool("AGI_RAG_QUERY_VARIANTS_ENABLED", c.rag_query_variants_enabled)
    c.rag_query_variants_max = _env_int("AGI_RAG_QUERY_VARIANTS_MAX", c.rag_query_variants_max)
    c.rag_query_routes_enabled = _env_bool("AGI_RAG_QUERY_ROUTES_ENABLED", c.rag_query_routes_enabled)
    c.rag_meta_tags_enabled = _env_bool("AGI_RAG_META_TAGS_ENABLED", c.rag_meta_tags_enabled)
    c.rag_meta_tags_llm_enabled = _env_bool("AGI_RAG_META_TAGS_LLM_ENABLED", c.rag_meta_tags_llm_enabled)
    c.rag_meta_tags_max_queries = _env_int("AGI_RAG_META_TAGS_MAX_QUERIES", c.rag_meta_tags_max_queries)
    meta_min_conf = os.environ.get("AGI_RAG_META_TAGS_LLM_MIN_CONFIDENCE")
    if meta_min_conf is not None:
        try:
            c.rag_meta_tags_llm_min_confidence = float(meta_min_conf)
        except ValueError:
            logger.warning("忽略无效浮点环境变量 AGI_RAG_META_TAGS_LLM_MIN_CONFIDENCE=%r", meta_min_conf)
    meta_boost_weight = os.environ.get("AGI_RAG_META_TAGS_BOOST_WEIGHT")
    if meta_boost_weight is not None:
        try:
            c.rag_meta_tags_boost_weight = float(meta_boost_weight)
        except ValueError:
            logger.warning("忽略无效浮点环境变量 AGI_RAG_META_TAGS_BOOST_WEIGHT=%r", meta_boost_weight)
    c.rag_search_timeout_ms = _env_int("AGI_RAG_SEARCH_TIMEOUT_MS", c.rag_search_timeout_ms)
    c.kg_search_timeout_ms = _env_int("AGI_KG_SEARCH_TIMEOUT_MS", c.kg_search_timeout_ms)
    c.rag_candidate_max_n = _env_int("AGI_RAG_CANDIDATE_MAX_N", c.rag_candidate_max_n)
    c.rag_generation_timeout_ms = _env_int("AGI_RAG_GENERATION_TIMEOUT_MS", c.rag_generation_timeout_ms)
    c.rag_generation_fallback_max_chars = _env_int(
        "AGI_RAG_GENERATION_FALLBACK_MAX_CHARS",
        c.rag_generation_fallback_max_chars,
    )
    c.rag_answer_gate_enabled = _env_bool("AGI_RAG_ANSWER_GATE_ENABLED", c.rag_answer_gate_enabled)
    c.rag_answer_gate_top_k = _env_int("AGI_RAG_ANSWER_GATE_TOP_K", c.rag_answer_gate_top_k)
    for env_name, attr in (
        ("AGI_RAG_ANSWER_GATE_CONFIDENCE_THRESHOLD", "rag_answer_gate_confidence_threshold"),
        ("AGI_RAG_ANSWER_GATE_MIN_TERM_COVERAGE", "rag_answer_gate_min_term_coverage"),
        ("AGI_RAG_ANSWER_GATE_METADATA_MIN", "rag_answer_gate_metadata_min"),
        ("AGI_RAG_ANSWER_GATE_DIRECT_MIN", "rag_answer_gate_direct_min"),
    ):
        value = os.environ.get(env_name)
        if value is not None:
            try:
                setattr(c, attr, float(value))
            except ValueError:
                logger.warning("忽略无效浮点环境变量 %s=%r", env_name, value)
    c.rag_worker_threads = _env_int("AGI_RAG_WORKER_THREADS", c.rag_worker_threads)
    c.rag_parallel_search_enabled = _env_bool("AGI_RAG_PARALLEL_SEARCH_ENABLED", c.rag_parallel_search_enabled)
    c.rag_upload_boost_enabled = _env_bool("AGI_RAG_UPLOAD_BOOST_ENABLED", c.rag_upload_boost_enabled)
    c.rag_upload_boost_recent_docs = _env_int("AGI_RAG_UPLOAD_BOOST_RECENT_DOCS", c.rag_upload_boost_recent_docs)
    c.rag_upload_boost_max_chunks = _env_int("AGI_RAG_UPLOAD_BOOST_MAX_CHUNKS", c.rag_upload_boost_max_chunks)
    upload_weight = os.environ.get("AGI_RAG_UPLOAD_BOOST_WEIGHT")
    if upload_weight is not None:
        try:
            c.rag_upload_boost_weight = float(upload_weight)
        except ValueError:
            logger.warning("忽略无效浮点环境变量 AGI_RAG_UPLOAD_BOOST_WEIGHT=%r", upload_weight)
    c.rag_metadata_boost_enabled = _env_bool("AGI_RAG_METADATA_BOOST_ENABLED", c.rag_metadata_boost_enabled)
    metadata_weight = os.environ.get("AGI_RAG_METADATA_BOOST_WEIGHT")
    if metadata_weight is not None:
        try:
            c.rag_metadata_boost_weight = float(metadata_weight)
        except ValueError:
            logger.warning("忽略无效浮点环境变量 AGI_RAG_METADATA_BOOST_WEIGHT=%r", metadata_weight)
    c.rag_rerank_enabled = _env_bool("AGI_RAG_RERANK_ENABLED", c.rag_rerank_enabled)
    c.rag_reranker_provider = os.environ.get("AGI_RAG_RERANKER_PROVIDER", c.rag_reranker_provider)
    c.rag_reranker_model_id = os.environ.get("AGI_RAG_RERANKER_MODEL_ID", c.rag_reranker_model_id)
    c.rag_reranker_model_path = os.environ.get("AGI_RAG_RERANKER_MODEL_PATH", c.rag_reranker_model_path)
    c.rag_reranker_device = os.environ.get("AGI_RAG_RERANKER_DEVICE", c.rag_reranker_device)
    c.rag_reranker_batch_size = _env_int("AGI_RAG_RERANKER_BATCH_SIZE", c.rag_reranker_batch_size)
    c.rag_reranker_candidate_top_k = _env_int("AGI_RAG_RERANKER_CANDIDATE_TOP_K", c.rag_reranker_candidate_top_k)
    c.rag_reranker_max_length = _env_int("AGI_RAG_RERANKER_MAX_LENGTH", c.rag_reranker_max_length)
    c.rag_reranker_input_mode = os.environ.get("AGI_RAG_RERANKER_INPUT_MODE", c.rag_reranker_input_mode)
    c.rag_reranker_input_neighbor_window = _env_int(
        "AGI_RAG_RERANKER_INPUT_NEIGHBOR_WINDOW",
        c.rag_reranker_input_neighbor_window,
    )
    c.rag_reranker_query_mode = os.environ.get(
        "AGI_RAG_RERANKER_QUERY_MODE",
        c.rag_reranker_query_mode,
    )
    c.rag_reranker_final_score_mode = os.environ.get(
        "AGI_RAG_RERANKER_FINAL_SCORE_MODE",
        c.rag_reranker_final_score_mode,
    )
    reranker_candidate_weight = os.environ.get("AGI_RAG_RERANKER_CANDIDATE_SCORE_WEIGHT")
    if reranker_candidate_weight is not None:
        try:
            c.rag_reranker_candidate_score_weight = float(reranker_candidate_weight)
        except ValueError:
            logger.warning(
                "忽略无效浮点环境变量 AGI_RAG_RERANKER_CANDIDATE_SCORE_WEIGHT=%r",
                reranker_candidate_weight,
            )
    c.rag_reranker_group_score_mode = os.environ.get(
        "AGI_RAG_RERANKER_GROUP_SCORE_MODE",
        c.rag_reranker_group_score_mode,
    )
    reranker_group_weight = os.environ.get("AGI_RAG_RERANKER_GROUP_SCORE_WEIGHT")
    if reranker_group_weight is not None:
        try:
            c.rag_reranker_group_score_weight = float(reranker_group_weight)
        except ValueError:
            logger.warning(
                "忽略无效浮点环境变量 AGI_RAG_RERANKER_GROUP_SCORE_WEIGHT=%r",
                reranker_group_weight,
            )
    c.rag_reranker_group_score_top_n = _env_int(
        "AGI_RAG_RERANKER_GROUP_SCORE_TOP_N",
        c.rag_reranker_group_score_top_n,
    )
    reranker_metadata_weight = os.environ.get("AGI_RAG_RERANKER_METADATA_SCORE_WEIGHT")
    if reranker_metadata_weight is not None:
        try:
            c.rag_reranker_metadata_score_weight = float(reranker_metadata_weight)
        except ValueError:
            logger.warning(
                "忽略无效浮点环境变量 AGI_RAG_RERANKER_METADATA_SCORE_WEIGHT=%r",
                reranker_metadata_weight,
            )
    c.memory_embedding_enabled = _env_bool("AGI_MEMORY_EMBEDDING_ENABLED", c.memory_embedding_enabled)

    if c.rrf_constant_k <= 0:
        c.rrf_constant_k = 60
    if c.parent_chunk_size <= 0:
        c.parent_chunk_size = max(c.chunk_size * 4, 600)
    if c.parent_chunk_overlap < 0:
        c.parent_chunk_overlap = max(c.chunk_overlap * 2, 0)
    if c.semantic_weight <= 0:
        c.semantic_weight = 0.7
    if c.bm25_weight <= 0:
        c.bm25_weight = 1.0
    if c.kg_weight <= 0:
        c.kg_weight = 0.3
    if c.kg_search_timeout_ms <= 0:
        c.kg_search_timeout_ms = 2000
    if c.neo4j_max_hops <= 0:
        c.neo4j_max_hops = 2
    if c.neo4j_max_hops > 3:
        c.neo4j_max_hops = 3
    if c.rag_fetch_multiplier <= 0:
        c.rag_fetch_multiplier = 5
    if c.rag_candidate_max_n < 0:
        c.rag_candidate_max_n = 0
    if c.rag_context_top_k <= 0:
        c.rag_context_top_k = 8
    if c.rag_neighbor_window < 0:
        c.rag_neighbor_window = 1
    if c.rag_max_context_chars <= 0:
        c.rag_max_context_chars = 12000
    c.rag_reranker_provider = (c.rag_reranker_provider or "none").strip().lower()
    if c.rag_reranker_provider not in {"none", "local"}:
        c.rag_reranker_provider = "none"
    c.rag_reranker_model_id = (c.rag_reranker_model_id or "BAAI/bge-reranker-v2-m3").strip()
    c.rag_reranker_device = (c.rag_reranker_device or "auto").strip().lower()
    if c.rag_reranker_device not in {"auto", "cpu", "mps", "cuda"}:
        c.rag_reranker_device = "auto"
    if c.rag_reranker_batch_size <= 0:
        c.rag_reranker_batch_size = 4
    if c.rag_reranker_candidate_top_k <= 0:
        c.rag_reranker_candidate_top_k = 20
    if c.rag_reranker_max_length <= 0:
        c.rag_reranker_max_length = 512
    c.rag_reranker_input_mode = (c.rag_reranker_input_mode or "raw").strip().lower()
    if c.rag_reranker_input_mode not in {"raw", "metadata_context"}:
        c.rag_reranker_input_mode = "raw"
    if c.rag_reranker_input_neighbor_window < 0:
        c.rag_reranker_input_neighbor_window = 0
    c.rag_reranker_query_mode = (c.rag_reranker_query_mode or "original").strip().lower()
    if c.rag_reranker_query_mode not in {"original", "original_plus_variants"}:
        c.rag_reranker_query_mode = "original"
    c.rag_reranker_final_score_mode = (c.rag_reranker_final_score_mode or "rerank_candidate_group_z").strip().lower()
    if c.rag_reranker_final_score_mode not in {"rerank", "rerank_candidate_z", "rerank_candidate_group_z"}:
        c.rag_reranker_final_score_mode = "rerank_candidate_group_z"
    if c.rag_reranker_candidate_score_weight < 0:
        c.rag_reranker_candidate_score_weight = 0.1
    c.rag_reranker_group_score_mode = (c.rag_reranker_group_score_mode or "source").strip().lower()
    if c.rag_reranker_group_score_mode not in {"doc", "source", "parent", "section"}:
        c.rag_reranker_group_score_mode = "source"
    if c.rag_reranker_group_score_weight < 0:
        c.rag_reranker_group_score_weight = 1.1
    if c.rag_reranker_group_score_top_n <= 0:
        c.rag_reranker_group_score_top_n = 2
    c.run_lease_seconds = max(10, int(c.run_lease_seconds or 30))
    c.run_heartbeat_interval_seconds = max(
        1,
        min(int(c.run_heartbeat_interval_seconds or 5), max(1, c.run_lease_seconds // 3)),
    )
    if c.rag_reranker_metadata_score_weight < 0:
        c.rag_reranker_metadata_score_weight = 0.5
    if c.rag_milvus_dim <= 0:
        c.rag_milvus_dim = 1024
    if c.rag_rewrite_num_queries <= 0:
        c.rag_rewrite_num_queries = 3
    if c.rag_rewrite_timeout_ms <= 0:
        c.rag_rewrite_timeout_ms = 3000
    if c.rag_query_variants_max <= 0:
        c.rag_query_variants_max = 3
    if c.rag_search_timeout_ms <= 0:
        c.rag_search_timeout_ms = 12000
    if c.rag_generation_timeout_ms <= 0:
        c.rag_generation_timeout_ms = 20000
    if c.rag_generation_fallback_max_chars <= 0:
        c.rag_generation_fallback_max_chars = 2400
    if c.rag_answer_gate_top_k <= 0:
        c.rag_answer_gate_top_k = 8
    if c.rag_answer_gate_confidence_threshold < 0:
        c.rag_answer_gate_confidence_threshold = 0.22
    if c.rag_answer_gate_min_term_coverage < 0:
        c.rag_answer_gate_min_term_coverage = 0.12
    if c.rag_answer_gate_metadata_min < 0:
        c.rag_answer_gate_metadata_min = 3.0
    if c.rag_answer_gate_direct_min <= 0:
        c.rag_answer_gate_direct_min = 2.0
    if c.rag_worker_threads <= 0:
        c.rag_worker_threads = 6
    if c.rag_upload_boost_recent_docs <= 0:
        c.rag_upload_boost_recent_docs = 3
    if c.rag_upload_boost_weight <= 0:
        c.rag_upload_boost_weight = 4.0
    if c.rag_upload_boost_max_chunks <= 0:
        c.rag_upload_boost_max_chunks = 12
    if c.rag_metadata_boost_weight <= 0:
        c.rag_metadata_boost_weight = 0.75
    if c.embedding_batch_size <= 0:
        c.embedding_batch_size = 8
    if c.embedding_dim < 0:
        c.embedding_dim = 0
    if c.graph_max_replan < 0:
        c.graph_max_replan = 0
    c.embedding_provider = (c.embedding_provider or "").strip().lower()
    if not c.embedding_provider:
        c.embedding_provider = "api" if _has_real_secret(c.embedding_api_key) else "mock"
    if c.embedding_provider not in {"api", "local", "mock"}:
        c.embedding_provider = "api" if _has_real_secret(c.embedding_api_key) else "mock"
    c.embedding_device = (c.embedding_device or "auto").strip().lower()
    if c.embedding_device not in {"auto", "cpu", "mps", "cuda"}:
        c.embedding_device = "auto"
    if c.memory_consolidation_similarity <= 0:
        c.memory_consolidation_similarity = 0.80
    if c.memory_consolidation_dedup <= 0:
        c.memory_consolidation_dedup = 0.95
    if c.memory_consolidation_ttl_days <= 0:
        c.memory_consolidation_ttl_days = 30
    if c.memory_consolidation_decay_rate <= 0:
        c.memory_consolidation_decay_rate = 0.995
    if c.memory_consolidation_min_import <= 0:
        c.memory_consolidation_min_import = 0.3
    if c.memory_consolidation_trigger <= 0:
        c.memory_consolidation_trigger = 5
    if c.conversation_summary_trigger_messages <= 0:
        c.conversation_summary_trigger_messages = 12
    if c.conversation_summary_trigger_tokens <= 0:
        c.conversation_summary_trigger_tokens = 3200
    if c.conversation_summary_keep_recent_messages <= 0:
        c.conversation_summary_keep_recent_messages = 6
    if c.conversation_summary_max_chars <= 0:
        c.conversation_summary_max_chars = 900
    c.llm_context_window_tokens = max(2048, int(c.llm_context_window_tokens or 32768))
    c.llm_reserved_output_tokens = max(
        256,
        min(
            int(c.llm_reserved_output_tokens or 4096),
            c.llm_context_window_tokens - 512,
        ),
    )
    if c.web_source_cache_dynamic_ttl_s <= 0:
        c.web_source_cache_dynamic_ttl_s = 120
    if c.web_source_cache_static_ttl_s <= 0:
        c.web_source_cache_static_ttl_s = 900
    if c.hybrid_intent_shadow_timeout_s <= 0:
        c.hybrid_intent_shadow_timeout_s = 45
    if c.hybrid_intent_shadow_max_pending <= 0:
        c.hybrid_intent_shadow_max_pending = 4
    if c.hybrid_intent_shadow_max_completion_tokens < 512:
        c.hybrid_intent_shadow_max_completion_tokens = 2048
    c.web_source_cache_dir = os.path.abspath(os.path.expanduser(
        c.web_source_cache_dir or os.path.join(PROJECT_ROOT, ".cache", "web-source")
    ))
    c.skillhub_data_dir = os.path.abspath(os.path.expanduser(c.skillhub_data_dir or os.path.join(PROJECT_ROOT, "data", "skillhub")))
    c.llm_provider = (c.llm_provider or "").strip()
    c.llm_transport = (c.llm_transport or "chat-completions").strip().lower()
    if c.llm_transport not in {"chat-completions", "codex-responses-cli"}:
        logger.warning("忽略无效 LLM transport AGI_LLM_TRANSPORT=%r", c.llm_transport)
        c.llm_transport = "chat-completions"
    c.llm_reasoning_effort = (c.llm_reasoning_effort or "").strip().lower()
    if c.llm_reasoning_effort not in {"", "low", "medium", "high"}:
        logger.warning("忽略无效推理强度 AGI_LLM_REASONING_EFFORT=%r", c.llm_reasoning_effort)
        c.llm_reasoning_effort = ""
    if not c.llm_provider:
        llm_url = (c.llm_api_url or "").lower()
        if "xiaomimimo" in llm_url or "mimo" in (c.llm_model or "").lower():
            c.llm_provider = "mimo"
        elif "deepseek" in llm_url or "deepseek" in (c.llm_model or "").lower():
            c.llm_provider = "deepseek"
        elif _has_real_secret(c.llm_api_key):
            c.llm_provider = "openai-compatible"
        else:
            c.llm_provider = "mock"
    c.vision_provider = (c.vision_provider or c.llm_provider or "openai-compatible").strip()
    c.vision_reasoning_effort = (c.vision_reasoning_effort or "").strip().lower()
    if c.vision_reasoning_effort not in {"", "low", "medium", "high"}:
        logger.warning(
            "忽略无效视觉推理强度 AGI_VISION_REASONING_EFFORT=%r",
            c.vision_reasoning_effort,
        )
        c.vision_reasoning_effort = ""
    normalized_vision_order: List[str] = []
    vision_aliases = {"main": "primary", "agi": "primary", "terra": "primary"}
    for raw_provider in c.vision_provider_order:
        provider = vision_aliases.get(str(raw_provider).strip().lower(), str(raw_provider).strip().lower())
        if provider in {"primary", "mimo"} and provider not in normalized_vision_order:
            normalized_vision_order.append(provider)
    c.vision_provider_order = normalized_vision_order or ["primary", "mimo"]
    if c.vision_timeout_s <= 0:
        c.vision_timeout_s = max(1, c.llm_timeout_s)
    if c.vision_circuit_cooldown_s <= 0:
        c.vision_circuit_cooldown_s = 60
    if c.vision_stream is None:
        c.vision_stream = bool(c.vision_reasoning_effort)

    return c
