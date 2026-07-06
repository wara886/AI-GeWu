import os
import sys
import json
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml


FINAL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FINAL_ROOT not in sys.path:
    sys.path.insert(0, FINAL_ROOT)

from config.config import default_config
from internal.agent.agent import ChatOptions, UnifiedAgent
from internal.promptctx.promptctx import (
    ContextQuery,
    StepObservation,
    TaskMemBuffer,
    ToolCallTrace,
    ToolStateTracker,
    build_default_assembler,
)
from internal.rag import Engine, TextSplitter
from internal.runtime.runtime import RuntimeState
from internal.tools.tools import ToolExecutor, default_tools


class P0BaselineTests(unittest.TestCase):
    def test_placeholder_keys_are_not_treated_as_real_credentials(self):
        clear = {
            "AGI_LLM_API_KEY": "",
            "MIMO_API_KEY": "",
            "DEEPSEEK_API_KEY": "",
            "AGI_EMBEDDING_API_KEY": "",
            "AGI_EMBEDDING_PROVIDER": "",
            "AGI_EMBEDDING_MODEL_PATH": "",
        }
        with patch.dict(os.environ, clear, clear=False):
            for key in clear:
                os.environ.pop(key, None)
            cfg = default_config()
        self.assertFalse(cfg.is_real_llm())
        self.assertFalse(cfg.is_real_embedding())

    def test_environment_overrides_container_addresses(self):
        env = {
            "AGI_SERVER_PORT": "8088",
            "AGI_PG_HOST": "postgres",
            "AGI_ES_ADDRESSES": "http://elasticsearch:9200,http://backup:9200",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = default_config()
        self.assertEqual(cfg.server_port, "8088")
        self.assertEqual(cfg.pg_host, "postgres")
        self.assertEqual(
            cfg.es_addresses,
            ["http://elasticsearch:9200", "http://backup:9200"],
        )

    def test_mimo_env_key_enables_real_llm_when_agi_llm_is_unset(self):
        env = {
            "MIMO_API_KEY": "sk-mimo",
        }
        clear = {
            "AGI_LLM_API_URL": "",
            "AGI_LLM_API_KEY": "",
            "AGI_LLM_MODEL": "",
            "DEEPSEEK_API_KEY": "",
        }
        with patch.dict(os.environ, clear, clear=False):
            for key in clear:
                os.environ.pop(key, None)
            with patch.dict(os.environ, env, clear=False):
                cfg = default_config()

        self.assertTrue(cfg.is_real_llm())
        self.assertEqual(cfg.llm_api_url, "https://api.xiaomimimo.com/v1/chat/completions")
        self.assertEqual(cfg.llm_api_key, "sk-mimo")
        self.assertEqual(cfg.llm_model, "mimo-v2.5")

    def test_deepseek_env_key_enables_real_llm_when_mimo_is_unset(self):
        env = {
            "DEEPSEEK_API_KEY": "sk-deepseek",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com/v1",
            "DEEPSEEK_MODEL": "deepseek-v4-pro",
        }
        clear = {
            "AGI_LLM_API_URL": "",
            "AGI_LLM_API_KEY": "",
            "AGI_LLM_MODEL": "",
            "MIMO_API_KEY": "",
        }
        with patch.dict(os.environ, clear, clear=False):
            for key in clear:
                os.environ.pop(key, None)
            with patch.dict(os.environ, env, clear=False):
                cfg = default_config()

        self.assertTrue(cfg.is_real_llm())
        self.assertEqual(cfg.llm_api_url, "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(cfg.llm_api_key, "sk-deepseek")
        self.assertEqual(cfg.llm_model, "deepseek-v4-pro")

    def test_explicit_agi_llm_config_takes_precedence_over_provider_fallbacks(self):
        env = {
            "AGI_LLM_API_URL": "https://custom.example/v1/chat/completions",
            "AGI_LLM_API_KEY": "sk-custom",
            "AGI_LLM_MODEL": "custom-chat",
            "MIMO_API_KEY": "sk-mimo",
            "DEEPSEEK_API_KEY": "sk-deepseek",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = default_config()

        self.assertTrue(cfg.is_real_llm())
        self.assertEqual(cfg.llm_api_url, "https://custom.example/v1/chat/completions")
        self.assertEqual(cfg.llm_api_key, "sk-custom")
        self.assertEqual(cfg.llm_model, "custom-chat")

    def test_local_embedding_provider_is_treated_as_real_embedding(self):
        env = {
            "AGI_EMBEDDING_PROVIDER": "local",
            "AGI_EMBEDDING_MODEL_PATH": "/tmp/bge-m3",
            "AGI_EMBEDDING_DEVICE": "cpu",
            "AGI_EMBEDDING_BATCH_SIZE": "2",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = default_config()
        self.assertTrue(cfg.is_real_embedding())
        self.assertEqual(cfg.embedding_provider, "local")
        self.assertEqual(cfg.embedding_model_path, "/tmp/bge-m3")
        self.assertEqual(cfg.embedding_device, "cpu")
        self.assertEqual(cfg.embedding_batch_size, 2)

    def test_local_embedding_provider_missing_model_path_raises_clear_error(self):
        from internal.llm.local_embedding import LocalBGEEmbedder, LocalEmbeddingError, QUERY_PREFIX

        self.assertIn("检索", QUERY_PREFIX)
        embedder = LocalBGEEmbedder(model_path="/tmp/definitely-missing-bge-m3")
        with self.assertRaisesRegex(LocalEmbeddingError, "模型路径不存在"):
            embedder.embed_documents(["hello"])

    def test_llm_local_embedding_uses_query_and_document_paths(self):
        from internal.llm import llm as llm_module

        cfg = SimpleNamespace(
            embedding_provider="local",
            embedding_model_path="/tmp/bge-m3",
            embedding_device="cpu",
            embedding_batch_size=4,
        )

        class FakeLocalEmbedder:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def embed_query(self, text):
                return [1.0] * 1024

            def embed_documents(self, texts):
                return [[2.0] * 1024 for _ in texts]

        with patch.object(llm_module, "LocalBGEEmbedder", FakeLocalEmbedder):
            client = llm_module.Client(cfg)
            self.assertEqual(client.embed("query", purpose="query")[0], 1.0)
            self.assertEqual(client.embed("doc")[0], 2.0)

    def test_long_term_memory_can_use_distinct_query_embed_fn(self):
        from internal.memory.memory import LongTerm

        memory = LongTerm(SimpleNamespace(), SimpleNamespace(load_long_term_items=lambda: []))
        memory.items = [SimpleNamespace(content="doc", importance=0.5, embedding=[1.0, 0.0])]
        memory.set_embed_fn(lambda text: [0.0, 1.0])
        memory.set_query_embed_fn(lambda text: [1.0, 0.0])

        recalled = memory.recall("query", top_k=1)

        self.assertEqual(recalled[0].content, "doc")

    def test_text_splitter_preserves_overlap(self):
        chunks = TextSplitter(chunk_size=4, overlap=1).split("abcdefgh")
        self.assertEqual([chunk.content for chunk in chunks], ["abcd", "defg", "gh"])

    def test_rrf_uses_one_based_ranks(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(rrf_constant_k=60, semantic_weight=1.0, bm25_weight=1.0)
        fused = engine._rrf_fuse(
            [{"pg_id": 1, "content": "first"}],
            [{"pg_id": 1, "content": "first"}],
            top_k=1,
        )
        self.assertAlmostEqual(fused[0]["score"], 2 / 61)
        self.assertEqual(fused[0]["source"], "hybrid")

    def test_rrf_can_fuse_kg_with_dense_and_bm25_by_pg_id(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rrf_constant_k=60,
            semantic_weight=1.0,
            bm25_weight=1.0,
            kg_weight=0.5,
        )

        fused = engine._rrf_fuse(
            [{"pg_id": 1, "content": "dense", "external_chunk_id": "c1"}],
            [{"pg_id": 1, "title": "bm25"}],
            top_k=1,
            kg_results=[{"pg_id": 1, "source_path": "kg.md"}],
        )

        self.assertAlmostEqual(fused[0]["score"], 2.5 / 61)
        self.assertEqual(fused[0]["source"], "hybrid")
        self.assertEqual(fused[0]["title"], "bm25")
        self.assertEqual(fused[0]["source_path"], "kg.md")

    def test_rrf_ignores_candidates_without_pg_id(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(rrf_constant_k=60, semantic_weight=1.0, bm25_weight=1.0, kg_weight=0.3)

        fused = engine._rrf_fuse(
            [{"content": "legacy"}],
            [{"pg_id": 2, "content": "ok"}],
            top_k=5,
        )

        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["pg_id"], 2)

    def test_parent_child_ingest_writes_parent_content_and_external_id(self):
        class FakeInfra:
            ready = SimpleNamespace(milvus="disconnected", postgresql="connected")

            def __init__(self):
                self.saved = []
                self.indexed = []
                self.events = []

            def count_rag_chunks(self):
                return 0

            def save_rag_chunk(self, doc_hash, chunk_idx, content, embedding_json, **metadata):
                self.saved.append((doc_hash, chunk_idx, content, metadata))
                return len(self.saved)

            def index_rag_chunk(self, pg_id, content, doc_hash, chunk_idx, **metadata):
                self.indexed.append((pg_id, content, doc_hash, chunk_idx, metadata))

            def publish_event(self, event_type, payload):
                self.events.append((event_type, payload))

            def neo4j_available(self):
                return False

        cfg = SimpleNamespace(
            chunk_size=4,
            chunk_overlap=1,
            parent_chunk_size=8,
            parent_chunk_overlap=0,
            rag_milvus_dim=1024,
            is_real_embedding=lambda: False,
        )
        llm = SimpleNamespace(cfg=cfg, embed=lambda text, purpose="document": [0.1] * 768)
        engine = Engine(cfg, FakeInfra(), llm)

        count = engine.ingest("abcdefghijkl")

        self.assertGreater(count, 2)
        first_meta = engine.inf.saved[0][3]
        self.assertTrue(first_meta["external_chunk_id"])
        self.assertEqual(first_meta["source_path"], "upload")
        self.assertEqual(first_meta["parent_content"], "abcdefgh")
        self.assertEqual(first_meta["parent_chunk_idx"], 0)

    def test_parse_query_rewrites_accepts_json_and_code_fence(self):
        engine = Engine.__new__(Engine)

        rewrites = engine._parse_rewrites('```json\n{"rewrites":["Milvus active standby","rootCoord config"]}\n```')

        self.assertEqual(rewrites, ["Milvus active standby", "rootCoord config"])

    def test_query_rewrite_falls_back_to_original_when_llm_unavailable(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rag_rewrite_enabled=True,
            rag_rewrite_num_queries=3,
            rag_query_variants_enabled=False,
        )
        engine._llm = SimpleNamespace(cfg=SimpleNamespace(is_real_llm=lambda: False))

        self.assertEqual(engine._rewrite_queries("原始问题"), ["原始问题"])

    def test_query_variants_are_config_gated_and_deduped(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rag_rewrite_enabled=False,
            rag_rewrite_num_queries=3,
            rag_query_variants_enabled=True,
            rag_query_variants_max=3,
            rag_query_routes_enabled=False,
        )
        engine._llm = SimpleNamespace(cfg=SimpleNamespace(is_real_llm=lambda: False))

        queries = engine._rewrite_queries("如何通过CSV文件为Docker组织邀请多名成员？")

        self.assertEqual(queries[0], "如何通过CSV文件为Docker组织邀请多名成员？")
        self.assertEqual(len(queries), 3)
        self.assertTrue(any("invite" in item.lower() for item in queries[1:]))

    def test_query_variants_survive_llm_rewrite_timeout(self):
        from concurrent.futures import ThreadPoolExecutor

        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rag_rewrite_enabled=True,
            rag_rewrite_num_queries=3,
            rag_rewrite_timeout_ms=1,
            rag_query_variants_enabled=True,
            rag_query_variants_max=2,
            rag_query_routes_enabled=False,
        )
        engine._executor = ThreadPoolExecutor(max_workers=1)
        engine._llm = SimpleNamespace(
            cfg=SimpleNamespace(is_real_llm=lambda: True),
            chat=lambda *_args, **_kwargs: (time.sleep(0.05) or '{"rewrites":["slow"]}'),
        )
        try:
            queries = engine._rewrite_queries("如何通过CSV文件为Docker组织邀请多名成员？")
        finally:
            engine._executor.shutdown(wait=False)

        self.assertEqual(queries[0], "如何通过CSV文件为Docker组织邀请多名成员？")
        self.assertTrue(any("invite" in item.lower() for item in queries[1:]))
        self.assertNotIn("slow", queries)

    def test_query_rewrite_timeout_falls_back_to_original(self):
        from concurrent.futures import ThreadPoolExecutor

        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rag_rewrite_enabled=True,
            rag_rewrite_num_queries=3,
            rag_rewrite_timeout_ms=1,
            rag_query_variants_enabled=False,
        )
        engine._executor = ThreadPoolExecutor(max_workers=1)
        engine._llm = SimpleNamespace(
            cfg=SimpleNamespace(is_real_llm=lambda: True),
            chat=lambda *_args, **_kwargs: (time.sleep(0.05) or '{"rewrites":["slow"]}'),
        )
        try:
            self.assertEqual(engine._rewrite_queries("原始问题"), ["原始问题"])
        finally:
            engine._executor.shutdown(wait=False)

    def test_query_variants_config_can_be_overridden_by_env(self):
        env = {
            "AGI_RAG_QUERY_VARIANTS_ENABLED": "true",
            "AGI_RAG_QUERY_VARIANTS_MAX": "5",
            "AGI_RAG_QUERY_ROUTES_ENABLED": "true",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = default_config()

        self.assertTrue(cfg.rag_query_variants_enabled)
        self.assertEqual(cfg.rag_query_variants_max, 5)
        self.assertTrue(cfg.rag_query_routes_enabled)

    def test_generation_timeout_returns_context_fallback(self):
        from concurrent.futures import ThreadPoolExecutor

        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(rag_generation_timeout_ms=1, rag_generation_fallback_max_chars=80)
        engine._executor = ThreadPoolExecutor(max_workers=1)
        engine._generate_fn = lambda *_args: (time.sleep(0.05) or "slow answer")
        try:
            answer = engine._generate_with_timeout("system", "user", "context body")
        finally:
            engine._executor.shutdown(wait=False)

        self.assertIn("知识库检索结果", answer)
        self.assertIn("context body", answer)

    def test_compose_matches_application_port_and_container_hosts(self):
        with open(os.path.join(FINAL_ROOT, "config", "config.yaml"), encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        with open(os.path.join(FINAL_ROOT, "docker-compose.yml"), encoding="utf-8") as handle:
            compose = yaml.safe_load(handle)

        app = compose["services"]["app"]
        self.assertEqual(str(config["server"]["port"]), "8080")
        self.assertIn("8080:8080", app["ports"])
        self.assertEqual(app["environment"]["AGI_PG_HOST"], "postgres")
        self.assertEqual(app["environment"]["AGI_ES_ADDRESSES"], "http://elasticsearch:9200")
        self.assertEqual(app["environment"]["AGI_MILVUS_HOST"], "milvus")
        self.assertEqual(app["environment"]["AGI_KAFKA_BROKERS"], "kafka:9092")

    def test_benchmark_chunk_import_writes_pg_and_es_without_embedding_by_default(self):
        from internal.rag.benchmark_import import import_benchmark_chunks

        class FakeInfra:
            def __init__(self):
                self.ready = SimpleNamespace(milvus="disconnected")
                self.saved = []
                self.indexed = []

            def save_rag_chunk(self, doc_hash, chunk_idx, content, embedding_json, **metadata):
                self.saved.append((doc_hash, chunk_idx, content, embedding_json, metadata))
                return 101

            def index_rag_chunk(self, pg_id, content, doc_hash, chunk_idx, **metadata):
                self.indexed.append((pg_id, content, doc_hash, chunk_idx, metadata))

            def insert_rag_chunks(self, pg_ids, contents, embeddings):
                raise AssertionError("Milvus insertion should not run without embeddings")

            def publish_event(self, event_type, payload):
                self.event = (event_type, payload)

        class NoEmbeddingClient:
            def embed(self, text):
                raise AssertionError("Embedding should not be called by default")

        row = {
            "chunk_id": "doc_demo_000000",
            "doc_id": "doc_demo",
            "text": "rootCoord.activeStandby.enabled controls coordinator HA.",
            "title": "Coordinator HA",
            "source_path": "site/en/reference/coordinator_ha.md",
            "source_url": "https://example.test/coordinator_ha.md",
            "language": "en",
            "domain": "vector-database",
            "metadata": {"chunk_start": 0, "chunk_end": 64},
        }
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".jsonl") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            infra = FakeInfra()
            summary = import_benchmark_chunks(handle.name, infra, llm=NoEmbeddingClient())

        self.assertEqual(summary["chunks_imported"], 1)
        self.assertEqual(infra.saved[0][0], "doc_demo")
        self.assertEqual(infra.saved[0][1], 0)
        self.assertEqual(infra.saved[0][3], "[]")
        self.assertEqual(infra.saved[0][4]["external_chunk_id"], "doc_demo_000000")
        self.assertEqual(infra.saved[0][4]["title"], "Coordinator HA")
        self.assertTrue(infra.saved[0][4]["parent_content"])
        self.assertEqual(infra.indexed[0][0], 101)
        self.assertEqual(infra.indexed[0][4]["source_path"], "site/en/reference/coordinator_ha.md")

    def test_backfill_flush_deletes_old_vectors_and_inserts_embeddings(self):
        from scripts.backfill_milvus_embeddings import flush_batch

        class FakeInfra:
            cfg = SimpleNamespace(rag_milvus_dim=3)

            def __init__(self):
                self.deleted = []
                self.inserted = []

            def delete_rag_chunks_from_milvus(self, pg_ids):
                self.deleted.append(pg_ids)

            def insert_rag_chunks(self, pg_ids, contents, embeddings, metadata_rows=None):
                self.inserted.append((pg_ids, contents, embeddings, metadata_rows))

        class FakeLLM:
            def embed(self, text, purpose="document"):
                self.last_purpose = purpose
                return [float(len(text)), 0.0, 1.0]

        infra = FakeInfra()
        llm = FakeLLM()
        count = flush_batch(
            infra,
            llm,
            [
                (7, "abc", {"external_chunk_id": "c7"}),
                (8, "defg", {"external_chunk_id": "c8"}),
            ],
            dry_run=False,
        )

        self.assertEqual(count, 2)
        self.assertEqual(infra.deleted, [[7, 8]])
        self.assertEqual(infra.inserted[0][0], [7, 8])
        self.assertEqual(infra.inserted[0][2][0], [3.0, 0.0, 1.0])
        self.assertEqual(infra.inserted[0][3][0]["external_chunk_id"], "c7")
        self.assertEqual(llm.last_purpose, "document")

    def test_backfill_flush_dry_run_does_not_write_milvus(self):
        from scripts.backfill_milvus_embeddings import flush_batch

        inf = MagicMock()
        llm = MagicMock()
        count = flush_batch(inf, llm, [(1, "x", {})], dry_run=True)

        self.assertEqual(count, 1)
        llm.embed.assert_not_called()
        inf.delete_rag_chunks_from_milvus.assert_not_called()
        inf.insert_rag_chunks.assert_not_called()

    def test_frontend_renders_flat_rag_results_returned_by_backend(self):
        with open(os.path.join(FINAL_ROOT, "frontend", "index.html"), encoding="utf-8") as handle:
            html = handle.read()
        self.assertIn("r.content ||", html)
        self.assertIn("r.score", html)
        self.assertIn("r.source_path", html)
        self.assertIn("data.search_results.slice(0, 5)", html)

    def test_rag_es_query_boosts_technical_terms_and_source_fields(self):
        from internal.infra.infra import build_rag_search_body, extract_technical_terms

        query = "在 Milvus 中 rootCoord.activeStandby.enabled 是什么配置？"
        self.assertIn("rootCoord.activeStandby.enabled", extract_technical_terms(query))

        body = build_rag_search_body(query, top_k=5)
        serialized = json.dumps(body, ensure_ascii=False)
        self.assertIn("source_path", serialized)
        self.assertIn("title", serialized)
        self.assertIn("rootCoord.activeStandby.enabled", serialized)
        self.assertGreater(serialized.count("match_phrase"), 1)
        self.assertIn("external_chunk_id", serialized)

    def test_hydrate_rag_results_filters_rows_without_external_chunk_id(self):
        from internal.infra.infra import Infrastructure

        inf = Infrastructure.__new__(Infrastructure)
        inf.load_rag_chunks_by_ids = lambda ids: [
            {
                "pg_id": 1,
                "content": "normative chunk",
                "external_chunk_id": "doc_demo_000000",
                "title": "Demo",
            },
            {
                "pg_id": 2,
                "content": "legacy upload chunk",
                "external_chunk_id": "",
            },
        ]

        rows = inf.hydrate_rag_results(
            [
                {"pg_id": 1, "content": "stale", "score": 1.0},
                {"pg_id": 2, "content": "legacy", "score": 0.9},
                {"pg_id": 3, "content": "missing", "score": 0.8},
            ],
            require_external_chunk_id=True,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["external_chunk_id"], "doc_demo_000000")
        self.assertEqual(rows[0]["content"], "normative chunk")

    def test_hydrate_rag_results_preserves_parent_content(self):
        from internal.infra.infra import Infrastructure

        inf = Infrastructure.__new__(Infrastructure)
        inf.load_rag_chunks_by_ids = lambda ids: [
            {
                "pg_id": 1,
                "content": "child",
                "external_chunk_id": "doc_demo_000001",
                "parent_content": "larger parent context",
                "parent_chunk_idx": 0,
            }
        ]

        rows = inf.hydrate_rag_results([{"pg_id": 1, "content": "stale", "score": 1.0}])

        self.assertEqual(rows[0]["content"], "child")
        self.assertEqual(rows[0]["parent_content"], "larger parent context")

    def test_kg_store_indexes_and_searches_with_mock_neo4j(self):
        from internal.rag.kg import KGStore

        class FakeRecord:
            def __init__(self, data):
                self.data = data

            def get(self, key):
                return self.data.get(key)

        class FakeSession:
            def __init__(self):
                self.queries = []

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def run(self, query, params=None):
                self.queries.append((query, params or {}))
                if "RETURN pg_id" in query:
                    return [FakeRecord({"pg_id": 7, "seeds": ["Milvus"], "neighbors": ["rootCoord"]})]
                return SimpleNamespace(consume=lambda: None)

        class FakeInfra:
            def __init__(self):
                self.session = FakeSession()

            def neo4j_available(self):
                return True

            def neo4j_session(self):
                return self.session

            def hydrate_rag_results(self, hits, require_external_chunk_id=True):
                return [{**hits[0], "content": "chunk", "external_chunk_id": "c7"}]

        store = KGStore(
            FakeInfra(),
            SimpleNamespace(neo4j_max_hops=2, kg_weight=0.3),
            lambda _system, _user: '{"entities":["Milvus","rootCoord"],"relations":[{"from":"Milvus","to":"rootCoord","type":"MENTIONS"}]}',
        )

        store.index_document("doc", [{"pg_id": 7, "content": "Milvus rootCoord", "chunk_idx": 0}])
        hits = store.search("Milvus rootCoord", top_k=3)

        self.assertEqual(hits[0]["pg_id"], 7)
        self.assertEqual(hits[0]["external_chunk_id"], "c7")
        self.assertTrue(any("MERGE (c:Chunk" in query for query, _params in store.inf.session.queries))
        self.assertTrue(any("MENTIONED_IN" in query for query, _params in store.inf.session.queries))

    def test_upload_boost_promotes_recent_upload_doc_for_upload_questions(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rag_upload_boost_enabled=True,
            rag_upload_boost_recent_docs=1,
            rag_upload_boost_weight=4.0,
            rag_upload_boost_max_chunks=5,
        )
        engine._recent_upload_doc_ids = ["upload-doc"]

        class FakeInfra:
            def load_recent_upload_doc_ids(self, limit=3):
                return ["upload-doc"]

            def load_rag_chunks_by_doc_ids(self, doc_ids, limit=20):
                return [
                    {
                        "pg_id": 9,
                        "content": "The correct verification token is ZX-90210.",
                        "external_chunk_id": "upload-doc_000000",
                        "doc_id": "upload-doc",
                        "title": "Uploaded Document",
                        "source_path": "upload",
                    }
                ]

        engine.inf = FakeInfra()
        boosted = engine._apply_upload_boost(
            "上传文档 verification token 是什么",
            [{"pg_id": 1, "content": "other", "score": 10.0, "external_chunk_id": "doc_1"}],
            top_k=5,
        )

        self.assertEqual(boosted[0]["pg_id"], 9)
        self.assertIn("upload", boosted[0]["source"])

    def test_upload_boost_does_not_pollute_unrelated_questions(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rag_upload_boost_enabled=True,
            rag_upload_boost_recent_docs=1,
            rag_upload_boost_weight=4.0,
            rag_upload_boost_max_chunks=5,
        )
        engine._recent_upload_doc_ids = ["upload-doc"]

        class FakeInfra:
            def load_rag_chunks_by_doc_ids(self, doc_ids, limit=20):
                return [
                    {
                        "pg_id": 9,
                        "content": "The correct verification token is ZX-90210.",
                        "external_chunk_id": "upload-doc_000000",
                        "doc_id": "upload-doc",
                        "source_path": "upload",
                    }
                ]

        engine.inf = FakeInfra()
        boosted = engine._apply_upload_boost(
            "Docker 扩展可以包含哪些 file 组成部分",
            [{"pg_id": 1, "content": "docker", "score": 10.0, "external_chunk_id": "doc_1"}],
            top_k=5,
        )

        self.assertEqual(boosted[0]["pg_id"], 1)

    def test_parent_backfill_builds_parent_windows(self):
        from scripts.backfill_parent_content import build_updates

        rows = [
            {"pg_id": i + 1, "doc_id": "doc", "chunk_idx": i, "content": f"chunk {i}"}
            for i in range(5)
        ]

        updates = build_updates(rows, parent_size=3, parent_overlap=1)

        first = next(item for item in updates if item["pg_id"] == 1)
        fourth = next(item for item in updates if item["pg_id"] == 4)
        self.assertIn("chunk 0", first["parent_content"])
        self.assertIn("chunk 2", first["parent_content"])
        self.assertEqual(first["parent_chunk_idx"], 0)
        self.assertEqual(fourth["parent_chunk_idx"], 1)

    def test_neo4j_disabled_does_not_connect_or_crash(self):
        from internal.infra import infra as infra_module
        from internal.infra.infra import Infrastructure, Status

        inf = Infrastructure.__new__(Infrastructure)
        inf.cfg = SimpleNamespace(neo4j_enabled=False)
        inf.ready = Status()
        inf._neo4j = object()

        inf._connect_neo4j()

        self.assertEqual(inf.ready.neo4j, "disabled")

    def test_infrastructure_chat_history_is_safe_when_pg_unavailable(self):
        from internal.infra.infra import Infrastructure

        inf = Infrastructure.__new__(Infrastructure)
        inf._pg = None
        self.assertIsNone(inf.save_chat_history("user", "hello"))

    def test_explicit_rag_mode_prioritizes_rag_when_no_tool_is_selected(self):
        from internal.memory.memory import ShortTerm

        class FakeInfra:
            def __init__(self):
                self.saved = []
                self.events = []

            def save_chat_history(self, role, content):
                self.saved.append((role, content))

            def publish_event(self, event_type, payload):
                self.events.append((event_type, payload))

        class FakePreference:
            def get_all(self):
                return {}

        class FakeRag:
            loaded = True

            def __init__(self):
                self.called = False

            def query(self, question):
                self.called = True
                return "RAG answer", []

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent._cancel_event = SimpleNamespace(is_set=lambda: False, clear=lambda: None)
        agent.stm = ShortTerm(5)
        agent.inf = FakeInfra()
        agent.preference = FakePreference()
        agent.rag = FakeRag()
        agent.ltm = SimpleNamespace(items=[])
        agent.tool_executor = ToolExecutor(default_tools())
        agent._async_update_memory = lambda query, resp: None
        agent._maybe_consolidate_memory = lambda: None
        agent._build_memory_system_prefix = lambda query: ""
        agent._chat_response = lambda mem_prefix, hist_msgs: "chat"

        resp = agent.process_with_options(
            "现在几点？",
            ChatOptions(use_rag=True, selected_tools=[], explicit=True),
        )

        self.assertEqual(resp.mode, "rag")
        self.assertEqual(resp.answer, "RAG answer")
        self.assertTrue(agent.rag.called)

    def test_selected_tool_still_takes_precedence_over_rag(self):
        from internal.memory.memory import ShortTerm

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent._cancel_event = SimpleNamespace(is_set=lambda: False, clear=lambda: None)
        agent.stm = ShortTerm(5)
        agent.inf = SimpleNamespace(
            save_chat_history=lambda role, content: None,
            publish_event=lambda event_type, payload: None,
        )
        agent.preference = SimpleNamespace(get_all=lambda: {})
        agent.rag = SimpleNamespace(loaded=True, query=lambda question: ("RAG answer", []))
        agent.ltm = SimpleNamespace(items=[])
        agent.tool_executor = ToolExecutor(default_tools())
        agent._async_update_memory = lambda query, resp: None
        agent._maybe_consolidate_memory = lambda: None
        agent._build_memory_system_prefix = lambda query: ""
        agent._chat_response = lambda mem_prefix, hist_msgs: "chat"

        resp = agent.process_with_options(
            "现在几点？",
            ChatOptions(use_rag=True, selected_tools=["get_time"], explicit=True),
        )

        self.assertEqual(resp.mode, "tool")
        self.assertEqual(resp.tool_call["tool_name"], "get_time")

    def test_tool_executor_returns_structured_tool_result(self):
        executor = ToolExecutor(default_tools())

        result = executor.call_structured("get_time", {})

        self.assertTrue(result.success)
        self.assertTrue(result.payload)
        self.assertGreaterEqual(result.duration_ms, 0)
        self.assertEqual(result.metadata["tool_name"], "get_time")

    def test_tool_executor_structured_error_is_retry_aware(self):
        executor = ToolExecutor(default_tools())

        result = executor.call_structured("missing_tool", {})

        self.assertFalse(result.success)
        self.assertEqual(result.error.code, "not_found")
        self.assertFalse(result.error.retryable)

    def test_context_assembler_renders_schema_slots_and_traces(self):
        task_mem = TaskMemBuffer()
        task_mem.push(StepObservation(step_id=1, tool_name="search_web", result="result body"))
        tool_tracker = ToolStateTracker()
        tool_tracker.record(ToolCallTrace(tool_name="search_web", success=True, summary="result body"))
        assembler = build_default_assembler(
            preference_provider=lambda user_id: {"语言": "中文"} if user_id else {},
            recall_fn=lambda text, top_k: [SimpleNamespace(content="长期记忆", importance=0.9)],
            tool_provider=lambda: {"search_web": default_tools()[2]},
            planner_provider=lambda: SimpleNamespace(
                task_id="task-1",
                query="查资料",
                status="running",
                phase="executing",
                total_steps=2,
                current_step=0,
                interrupted_at=0,
                next_step_name="search",
                next_step_tool="search_web",
            ),
            task_mem=task_mem,
            tool_tracker=tool_tracker,
        )

        rendered = assembler.assemble(ContextQuery(text="查资料", mode="react", task_id="task-1")).render()

        self.assertIn("【硬性约束】", rendered)
        self.assertIn("【任务规划】", rendered)
        self.assertIn("【任务记忆】", rendered)
        self.assertIn("【可用工具】", rendered)
        self.assertIn("语言: 中文", rendered)
        self.assertIn("长期记忆", rendered)

    def test_runtime_state_tracks_status_and_snapshot(self):
        runtime = RuntimeState(task_id="task-1", query="hello")

        runtime.start("tool")
        runtime.step(name="调用工具", tool="get_time")
        runtime.complete()
        snapshot = runtime.snapshot()

        self.assertEqual(snapshot["status"], "completed")
        self.assertEqual(snapshot["phase"], "done")
        self.assertEqual(snapshot["mode"], "tool")
        self.assertEqual(snapshot["current_step"], 1)
        self.assertTrue(any(event["event"] == "complete" for event in snapshot["events"]))

    def test_agent_tool_response_contains_runtime_and_structured_tool_fields(self):
        from internal.memory.memory import ShortTerm

        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent._cancel_event = SimpleNamespace(is_set=lambda: False, clear=lambda: None)
        agent.stm = ShortTerm(5)
        agent.inf = SimpleNamespace(
            save_chat_history=lambda role, content: None,
            publish_event=lambda event_type, payload: None,
        )
        agent.preference = SimpleNamespace(get_all=lambda: {})
        agent.rag = SimpleNamespace(loaded=False)
        agent.ltm = SimpleNamespace(items=[], recall=lambda query, top_k: [])
        agent.tool_executor = ToolExecutor(default_tools())
        agent._async_update_memory = lambda query, resp: None
        agent._maybe_consolidate_memory = lambda: None
        agent._build_memory_system_prefix = lambda query: ""
        agent._chat_response = lambda mem_prefix, hist_msgs: "chat"

        resp = agent.process_with_options("现在几点？", ChatOptions(explicit=False))

        self.assertEqual(resp.mode, "tool")
        self.assertEqual(resp.task["status"], "completed")
        self.assertEqual(resp.task["mode"], "tool")
        self.assertIn("duration_ms", resp.tool_call)
        self.assertIn("metadata", resp.tool_call)

    def test_identity_prompt_uses_current_model_config(self):
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.cfg = SimpleNamespace(llm_provider="mimo", llm_model="mimo-v2.5")

        prompt = agent._identity_system_prompt()

        self.assertIn("provider=mimo", prompt)
        self.assertIn("model=mimo-v2.5", prompt)
        self.assertIn("不要使用用户偏好", prompt)

    def test_rag_generation_context_keeps_near_miss_answer_chunk(self):
        class FakeInfra:
            ready = SimpleNamespace(
                postgresql="connected",
                elasticsearch="connected",
                milvus="disconnected",
            )

            def search_rag_chunks(self, query, top_k):
                rows = []
                for i in range(1, 9):
                    text = f"Sentence Transformers background chunk {i}"
                    if i == 4:
                        text = "To create embeddings for queries, use the __encode_queries()__ method."
                    rows.append({
                        "pg_id": i,
                        "content": text,
                        "score": 100 - i,
                        "external_chunk_id": f"doc_demo_{i:06d}",
                        "doc_id": "doc_demo",
                        "title": "Sentence Transformers",
                        "source_path": "site/en/embeddings/embed-with-sentence-transform.md",
                    })
                return rows

            def load_rag_chunk_neighbors(self, rows, window=1, limit=100):
                return []

        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            top_k=3,
            rrf_constant_k=60,
            rag_milvus_dim=1024,
            semantic_weight=1.0,
            bm25_weight=1.0,
            rag_context_top_k=8,
            rag_fetch_multiplier=2,
            rag_neighbor_window=0,
            rag_max_context_chars=12000,
        )
        engine.inf = FakeInfra()
        engine._llm = SimpleNamespace(cfg=SimpleNamespace(is_real_embedding=lambda: False))
        engine._generate_fn = lambda _system_prompt, user_msg: user_msg

        answer, results = engine.query("使用Sentence Transformers为查询生成嵌入向量时，应该调用哪个方法？")

        self.assertIn("encode_queries", answer)
        self.assertGreaterEqual(len(results), 4)

    def test_rag_metadata_context_rerank_input_includes_neighbors(self):
        captured = {}

        class FakeReranker:
            def score(self, query, pairs):
                captured["pairs"] = list(pairs)
                return [1.0]

        class FakeInfra:
            def load_rag_chunk_neighbors(self, rows, window=1, limit=100):
                return [
                    {
                        "pg_id": 1,
                        "doc_id": "doc-a",
                        "chunk_idx": 0,
                        "content": "previous context",
                    },
                    {
                        "pg_id": 2,
                        "doc_id": "doc-a",
                        "chunk_idx": 1,
                        "content": "target chunk",
                    },
                    {
                        "pg_id": 3,
                        "doc_id": "doc-a",
                        "chunk_idx": 2,
                        "content": "next context",
                    },
                ]

        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            rag_rerank_enabled=True,
            rag_reranker_provider="local",
            rag_reranker_input_mode="metadata_context",
            rag_reranker_input_neighbor_window=1,
        )
        engine.inf = FakeInfra()
        engine._reranker = FakeReranker()

        rows = [
            {
                "pg_id": 2,
                "doc_id": "doc-a",
                "chunk_idx": 1,
                "content": "target chunk",
                "title": "Kafka Streams Guide",
                "source_path": "docs/streams.md",
                "score": 0.5,
            }
        ]
        result = engine._rerank("query", rows, top_k=1)

        scored_text = captured["pairs"][0]["text"]
        self.assertIn("Kafka Streams Guide", scored_text)
        self.assertIn("docs/streams.md", scored_text)
        self.assertIn("previous context", scored_text)
        self.assertIn("next context", scored_text)
        self.assertEqual(result[0]["content"], "target chunk")
        self.assertEqual(result[0]["rerank_input_mode"], "metadata_context")

    def test_rag_reranker_can_promote_larger_candidate_pool(self):
        class FakeReranker:
            def score(self, query, pairs):
                return [10.0 if item["pg_id"] == 4 else 0.1 for item in pairs]

        class FakeInfra:
            ready = SimpleNamespace(
                postgresql="connected",
                elasticsearch="connected",
                milvus="disconnected",
            )

            def search_rag_chunks(self, query, top_k):
                return [
                    {
                        "pg_id": i,
                        "content": f"candidate {i}",
                        "score": 100 - i,
                        "external_chunk_id": f"doc_demo_{i:06d}",
                        "doc_id": "doc_demo",
                        "chunk_idx": i,
                    }
                    for i in range(1, 7)
                ]

            def load_rag_chunk_neighbors(self, rows, window=1, limit=100):
                return []

        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(
            top_k=2,
            rrf_constant_k=60,
            rag_milvus_dim=1024,
            semantic_weight=1.0,
            bm25_weight=1.0,
            rag_context_top_k=2,
            rag_fetch_multiplier=3,
            rag_neighbor_window=0,
            rag_max_context_chars=12000,
            rag_rerank_enabled=True,
            rag_reranker_provider="local",
            rag_reranker_candidate_top_k=6,
            rag_reranker_input_mode="raw",
            rag_reranker_input_neighbor_window=0,
        )
        engine.inf = FakeInfra()
        engine._llm = SimpleNamespace(cfg=SimpleNamespace(is_real_embedding=lambda: False))
        engine._generate_fn = None
        engine._reranker = FakeReranker()

        _answer, results = engine.query("query")

        self.assertEqual(results[0]["pg_id"], 4)
        self.assertEqual(len(results), 2)


if __name__ == "__main__":
    unittest.main()
