import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import yaml


FINAL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FINAL_ROOT not in sys.path:
    sys.path.insert(0, FINAL_ROOT)

from config.config import default_config
from internal.rag import Engine, TextSplitter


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


if __name__ == "__main__":
    unittest.main()
