"""Cross-encoder reranking utilities for retrieval experiments."""

from __future__ import annotations

import atexit
import hashlib
import json
import multiprocessing
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence


class Reranker(Protocol):
    """Minimal interface shared by real and test rerankers."""

    name: str

    def score(self, query: str, pairs: Sequence[Dict]) -> List[float]:
        """Return one relevance score per candidate result."""


def rerank_results(
    query: str,
    results: Sequence[Dict],
    reranker: Reranker,
    *,
    top_k: Optional[int] = None,
) -> List[Dict]:
    """Rerank candidate results with a cross-encoder style scorer."""
    if not results:
        return []

    scores = reranker.score(query, results)
    if len(scores) != len(results):
        raise ValueError(
            f"reranker returned {len(scores)} scores for {len(results)} results"
        )

    reranked = []
    for item, rerank_score in zip(results, scores):
        row = dict(item)
        original_score = float(item.get("score", 0.0))
        row["pre_rerank_score"] = original_score
        row["rerank_score"] = float(rerank_score)
        row["score"] = float(rerank_score)
        row_scores = dict(item.get("scores") or {})
        row_scores["pre_rerank"] = original_score
        row_scores["reranker"] = float(rerank_score)
        row["scores"] = row_scores
        reranked.append(row)

    reranked.sort(key=lambda item: item["score"], reverse=True)
    if top_k is not None:
        reranked = reranked[:top_k]
    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
    return reranked


def _query_sha256(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def _display_path(path: Path) -> str:
    parts = path.parts
    if "data" in parts:
        return Path(*parts[parts.index("data"):]).as_posix()
    return path.as_posix()


class RerankScoreCache:
    """Small JSONL score cache keyed by query, chunk, model, and max length."""

    def __init__(self, path: str | Path, *, readonly: bool = False):
        self.path = Path(path)
        self.readonly = bool(readonly)
        self._scores: Dict[tuple[str, str, str, int], float] = {}
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (
                    str(row.get("query_sha256") or ""),
                    str(row.get("chunk_id") or ""),
                    str(row.get("model") or ""),
                    int(row.get("max_length") or 0),
                )
                if key[0] and key[1] and key[2]:
                    self._scores[key] = float(row["score"])

    def _key(self, query: str, chunk_id: str, model: str, max_length: int) -> tuple[str, str, str, int]:
        return (_query_sha256(query), chunk_id, model, int(max_length))

    def get(self, query: str, chunk_id: str, model: str, max_length: int) -> Optional[float]:
        key = self._key(query, chunk_id, model, max_length)
        if key in self._scores:
            self.hits += 1
            return self._scores[key]
        self.misses += 1
        return None

    def put(
        self,
        query: str,
        chunk_id: str,
        model: str,
        max_length: int,
        score: float,
    ) -> None:
        if self.readonly:
            return
        key = self._key(query, chunk_id, model, max_length)
        value = float(score)
        self._scores[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "query_sha256": key[0],
                "query": query,
                "chunk_id": chunk_id,
                "model": model,
                "max_length": int(max_length),
                "score": value,
            }, ensure_ascii=False) + "\n")
        self.writes += 1

    def stats(self) -> Dict[str, int | str]:
        total = self.hits + self.misses
        return {
            "path": _display_path(self.path),
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "requests": total,
        }


def _reranker_model_id(reranker: Reranker) -> str:
    return str(getattr(reranker, "model_name", getattr(reranker, "name", "reranker")))


def _reranker_max_length(reranker: Reranker) -> int:
    return int(getattr(reranker, "max_length", 0) or 0)


class CachedReranker:
    """Reranker wrapper that persists per-pair scores in a JSONL cache."""

    def __init__(self, reranker: Reranker, cache_path: str | Path, *, readonly: bool = False):
        self._reranker = reranker
        self._cache = RerankScoreCache(cache_path, readonly=readonly)
        self.model_name = _reranker_model_id(reranker)
        self.max_length = _reranker_max_length(reranker)

    @property
    def name(self) -> str:
        return getattr(self._reranker, "name", self.model_name)

    @property
    def cache_stats(self) -> Dict[str, int | str]:
        return self._cache.stats()

    def score(self, query: str, pairs: Sequence[Dict]) -> List[float]:
        scores: List[Optional[float]] = [None] * len(pairs)
        missing_pairs: List[Dict] = []
        missing_indices: List[int] = []

        for index, item in enumerate(pairs):
            chunk_id = str(item.get("chunk_id") or "")
            if not chunk_id:
                missing_pairs.append(item)
                missing_indices.append(index)
                continue
            cached = self._cache.get(query, chunk_id, self.model_name, self.max_length)
            if cached is None:
                missing_pairs.append(item)
                missing_indices.append(index)
            else:
                scores[index] = cached

        if missing_pairs:
            missing_scores = self._reranker.score(query, missing_pairs)
            if len(missing_scores) != len(missing_pairs):
                raise ValueError(
                    f"reranker returned {len(missing_scores)} scores for "
                    f"{len(missing_pairs)} cache misses"
                )
            for item, index, score in zip(missing_pairs, missing_indices, missing_scores):
                value = float(score)
                scores[index] = value
                chunk_id = str(item.get("chunk_id") or "")
                if chunk_id:
                    self._cache.put(
                        query,
                        chunk_id,
                        self.model_name,
                        self.max_length,
                        value,
                    )

        return [float(score) for score in scores]


class CrossEncoderReranker:
    """Local Hugging Face cross-encoder reranker.

    The default model is BAAI/bge-reranker-v2-m3. Imports happen lazily so unit
    tests can exercise the reranking contract without loading PyTorch.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._resolved_device = None

    @property
    def name(self) -> str:
        return self.model_name.rsplit("/", 1)[-1]

    def _device(self):
        if self._resolved_device is not None:
            return self._resolved_device
        import torch

        if self.device == "auto":
            if torch.cuda.is_available():
                self._resolved_device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self._resolved_device = "mps"
            else:
                self._resolved_device = "cpu"
        else:
            self._resolved_device = self.device
        return self._resolved_device

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        self._model.to(self._device())
        self._model.eval()

    def score(self, query: str, pairs: Sequence[Dict]) -> List[float]:
        self._load()
        scores: List[float] = []
        torch = self._torch
        assert torch is not None
        assert self._tokenizer is not None
        assert self._model is not None

        for start in range(0, len(pairs), self.batch_size):
            batch = list(pairs[start:start + self.batch_size])
            encoded = self._tokenizer(
                [query] * len(batch),
                [str(item.get("text") or "") for item in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {
                key: value.to(self._device())
                for key, value in encoded.items()
            }
            with torch.no_grad():
                output = self._model(**encoded)
                logits = output.logits
                if logits.ndim == 2 and logits.shape[-1] > 1:
                    batch_scores = logits[:, -1]
                else:
                    batch_scores = logits.reshape(-1)
            scores.extend(float(value) for value in batch_scores.detach().cpu().tolist())
        return scores


class RerankRetriever:
    """Retriever wrapper that reranks a larger candidate pool before truncating."""

    def __init__(
        self,
        base_retriever,
        reranker: Reranker,
        *,
        candidate_top_k: int = 50,
        score_cache_path: str | Path | None = None,
        cache_readonly: bool = False,
    ):
        self._base = base_retriever
        self._reranker = (
            CachedReranker(reranker, score_cache_path, readonly=cache_readonly)
            if score_cache_path
            else reranker
        )
        self._candidate_top_k = int(candidate_top_k)

    @property
    def name(self) -> str:
        return f"Rerank({self._base.name}+{self._reranker.name},top{self._candidate_top_k})"

    @property
    def embedder_name(self) -> str:
        return getattr(self._base, "embedder_name", self.name)

    @property
    def cache_stats(self) -> Optional[Dict[str, int | str]]:
        return getattr(self._reranker, "cache_stats", None)

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        candidate_k = max(top_k, self._candidate_top_k)
        candidates = self._base.search(query, top_k=candidate_k)
        return rerank_results(query, candidates, self._reranker, top_k=top_k)


def _reranker_worker(connection, config: Dict) -> None:
    try:
        reranker = CrossEncoderReranker(
            model_name=config.get("model_name", "BAAI/bge-reranker-v2-m3"),
            device=config.get("device", "auto"),
            batch_size=int(config.get("batch_size", 8)),
            max_length=int(config.get("max_length", 512)),
        )
        connection.send(("ready", {"name": reranker.name}))
        while True:
            command, payload = connection.recv()
            if command == "score":
                connection.send(("result", reranker.score(payload["query"], payload["pairs"])))
            elif command == "close":
                return
            else:
                raise ValueError(f"unknown reranker worker command: {command}")
    except BaseException as exc:
        connection.send(
            (
                "error",
                {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        )
    finally:
        connection.close()


class IsolatedReranker:
    """Reranker proxy whose PyTorch model lives in a spawned child process."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
    ):
        self._config = {
            "model_name": model_name,
            "device": device,
            "batch_size": int(batch_size),
            "max_length": int(max_length),
        }
        self._name = model_name.rsplit("/", 1)[-1]
        self._connection = None
        self._process = None
        atexit.register(self.close)

    @property
    def name(self) -> str:
        return self._name

    @property
    def model_name(self) -> str:
        return str(self._config["model_name"])

    @property
    def max_length(self) -> int:
        return int(self._config["max_length"])

    def _start(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=_reranker_worker,
            args=(child, self._config),
            daemon=True,
        )
        process.start()
        child.close()
        self._connection = parent
        self._process = process
        status, payload = parent.recv()
        if status == "error":
            self.close()
            raise RuntimeError(
                f"isolated reranker failed: {payload['type']}: {payload['message']}\n"
                f"{payload['traceback']}"
            )
        self._name = str(payload["name"])

    def score(self, query: str, pairs: Sequence[Dict]) -> List[float]:
        self._start()
        self._connection.send(("score", {"query": query, "pairs": list(pairs)}))
        status, result = self._connection.recv()
        if status == "error":
            self.close()
            raise RuntimeError(
                f"isolated reranker failed: {result['type']}: {result['message']}\n"
                f"{result['traceback']}"
            )
        return result

    def close(self) -> None:
        connection = self._connection
        process = self._process
        self._connection = None
        self._process = None
        if connection is not None:
            try:
                if process is not None and process.is_alive():
                    connection.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            connection.close()
        if process is not None:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
