"""
Configuration loader for RAG Benchmark.

Loads settings.yaml with support for environment variable interpolation (${VAR_NAME} syntax).
"""

import os
import re
from pathlib import Path
from typing import Any, Dict
import yaml


def _interpolate_env(value: Any) -> Any:
    """Recursively interpolate ${VAR_NAME} with environment variables."""
    if isinstance(value, str):
        pattern = re.compile(r'\$\{([^}]+)\}')
        return pattern.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    elif isinstance(value, dict):
        return {k: _interpolate_env(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_interpolate_env(v) for v in value]
    return value


class Config:
    """Typed accessor for benchmark configuration."""

    def __init__(self, raw: Dict[str, Any]):
        self._raw = raw

    @property
    def chunk_size(self) -> int:
        return self._raw.get("chunking", {}).get("chunk_size", 200)

    @property
    def chunk_overlap(self) -> int:
        return self._raw.get("chunking", {}).get("chunk_overlap", 50)

    @property
    def parent_chunk_size(self) -> int:
        return self._raw.get("chunking", {}).get("parent_chunk_size", 1200)

    @property
    def parent_chunk_overlap(self) -> int:
        return self._raw.get("chunking", {}).get("parent_chunk_overlap", 120)

    @property
    def top_k(self) -> int:
        return self._raw.get("retrieval", {}).get("top_k", 10)

    @property
    def rrf_constant_k(self) -> int:
        return self._raw.get("retrieval", {}).get("rrf_constant_k", 60)

    @property
    def rrf_dense_weight(self) -> float:
        return float(self._raw.get("retrieval", {}).get("rrf_dense_weight", 1.0))

    @property
    def rrf_bm25_weight(self) -> float:
        return float(self._raw.get("retrieval", {}).get("rrf_bm25_weight", 1.0))

    @property
    def rrf_fetch_multiplier(self) -> int:
        return int(self._raw.get("retrieval", {}).get("rrf_fetch_multiplier", 2))

    @property
    def weighted_rrf_grid(self) -> Dict[str, list]:
        return self._raw.get("weighted_rrf_grid", {
            "dense_weight": [1.0],
            "bm25_weight": [0.0, 0.05, 0.1, 0.2, 0.3],
            "rrf_k": [10, 20, 60],
            "fetch_multiplier": [5, 10],
        })

    @property
    def reranker_model_id(self) -> str:
        return str(self._raw.get("reranker", {}).get("model_id", "BAAI/bge-reranker-v2-m3"))

    @property
    def reranker_max_length(self) -> int:
        return int(self._raw.get("reranker", {}).get("max_length", 512))

    @property
    def recall_k_list(self):
        return self._raw.get("evaluation", {}).get("recall_k", [1, 3, 5, 10])

    @property
    def ndcg_k_list(self):
        return self._raw.get("evaluation", {}).get("ndcg_k", [3, 5, 10])

    @property
    def hit_rate_k_list(self):
        return self._raw.get("evaluation", {}).get("hit_rate_k", [1, 3, 5, 10])

    @property
    def embedding_models(self) -> Dict[str, Dict]:
        return {
            name: cfg for name, cfg in self._raw.get("embedding_models", {}).items()
            if cfg.get("enabled", False)
        }

    @property
    def chat_models(self) -> Dict[str, Dict]:
        return {
            name: cfg for name, cfg in self._raw.get("chat_models", {}).items()
            if cfg.get("enabled", False)
        }

    @property
    def crawler_config(self) -> Dict:
        return self._raw.get("crawler", {})

    @property
    def ragas_metrics(self):
        return self._raw.get("ragas", {}).get("metrics", [])

    def get(self, key: str, default=None):
        return self._raw.get(key, default)

    def raw(self) -> Dict:
        return self._raw


_CONFIG_CACHE = None


def load_config(path: str = None) -> Config:
    """Load and cache the configuration."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and path is None:
        return _CONFIG_CACHE

    if path is None:
        path = str(Path(__file__).parent / "settings.yaml")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    raw = _interpolate_env(raw)
    _CONFIG_CACHE = Config(raw)
    return _CONFIG_CACHE
