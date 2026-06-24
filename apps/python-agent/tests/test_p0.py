import os
import sys
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import yaml


FINAL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FINAL_ROOT not in sys.path:
    sys.path.insert(0, FINAL_ROOT)

from config.config import default_config
from internal.agent.agent import ChatOptions, UnifiedAgent
from internal.rag import Engine, TextSplitter
from internal.tools.tools import ToolExecutor, default_tools


class P0BaselineTests(unittest.TestCase):
    def test_placeholder_keys_are_not_treated_as_real_credentials(self):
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

    def test_text_splitter_preserves_overlap(self):
        chunks = TextSplitter(chunk_size=4, overlap=1).split("abcdefgh")
        self.assertEqual([chunk.content for chunk in chunks], ["abcd", "defg", "gh"])

    def test_rrf_uses_one_based_ranks(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(rrf_constant_k=60)
        fused = engine._rrf_fuse(
            [{"pg_id": 1, "content": "first"}],
            [{"pg_id": 1, "content": "first"}],
            top_k=1,
        )
        self.assertAlmostEqual(fused[0]["score"], 2 / 61)
        self.assertEqual(fused[0]["source"], "hybrid")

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
        self.assertEqual(infra.indexed[0][0], 101)
        self.assertEqual(infra.indexed[0][4]["source_path"], "site/en/reference/coordinator_ha.md")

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

    def test_infrastructure_chat_history_is_safe_when_pg_unavailable(self):
        from internal.infra.infra import Infrastructure

        inf = Infrastructure.__new__(Infrastructure)
        inf._pg = None
        self.assertIsNone(inf.save_chat_history("user", "hello"))

    def test_explicit_rag_mode_routes_realtime_questions_to_tools_first(self):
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
                return "RAG should not answer realtime tool questions", []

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

        self.assertEqual(resp.mode, "tool")
        self.assertEqual(resp.tool_call["tool_name"], "get_time")
        self.assertFalse(agent.rag.called)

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

        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(top_k=3, rrf_constant_k=60, rag_milvus_dim=1024)
        engine.inf = FakeInfra()
        engine._llm = SimpleNamespace(cfg=SimpleNamespace(is_real_embedding=lambda: False))
        engine._generate_fn = lambda _system_prompt, user_msg: user_msg

        answer, results = engine.query("使用Sentence Transformers为查询生成嵌入向量时，应该调用哪个方法？")

        self.assertIn("encode_queries", answer)
        self.assertGreaterEqual(len(results), 4)


if __name__ == "__main__":
    unittest.main()
