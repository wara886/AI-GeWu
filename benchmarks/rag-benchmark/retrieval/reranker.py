"""Cross-encoder reranking utilities for retrieval experiments."""

from __future__ import annotations

import atexit
import multiprocessing
import traceback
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

    def __init__(self, base_retriever, reranker: Reranker, *, candidate_top_k: int = 50):
        self._base = base_retriever
        self._reranker = reranker
        self._candidate_top_k = int(candidate_top_k)

    @property
    def name(self) -> str:
        return f"Rerank({self._base.name}+{self._reranker.name},top{self._candidate_top_k})"

    @property
    def embedder_name(self) -> str:
        return getattr(self._base, "embedder_name", self.name)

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
