"""Local embedding providers for the product RAG runtime."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import List


QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class LocalEmbeddingError(RuntimeError):
    pass


class LocalBGEEmbedder:
    """BAAI/bge-m3 compatible local embedder with mean pooling + L2 normalization."""

    dimension = 1024

    def __init__(
        self,
        *,
        model_path: str = "",
        device: str = "auto",
        batch_size: int = 8,
    ):
        self.model_path = model_path
        self.requested_device = device or "auto"
        self.batch_size = max(1, int(batch_size or 8))
        self.device = "cpu"
        self._tokenizer = None
        self._model = None
        self._lock = threading.RLock()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            if sys.platform == "darwin" and torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def _lazy_init(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.model_path:
                raise LocalEmbeddingError("本地 embedding provider 需要配置 embedding.model_path")
            path = Path(self.model_path).expanduser()
            if not path.exists():
                raise LocalEmbeddingError(f"本地 embedding 模型路径不存在: {path}")
            try:
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise LocalEmbeddingError("本地 embedding 需要安装 transformers 和 torch") from exc

            os.environ.setdefault("OMP_NUM_THREADS", "1")
            self.device = self._resolve_device(self.requested_device)
            tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            model = AutoModel.from_pretrained(
                str(path),
                local_files_only=True,
                low_cpu_mem_usage=False,
            )
            model.eval()
            if self.device != "cpu":
                model = model.to(self.device)

            self._tokenizer = tokenizer
            self._model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._embed([f"{QUERY_PREFIX}{text}"])[0]

    def _embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        self._lazy_init()
        import torch

        with self._lock:
            vectors: List[List[float]] = []
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                if self.device != "cpu":
                    encoded = {key: value.to(self.device) for key, value in encoded.items()}

                with torch.no_grad():
                    outputs = self._model(**encoded)
                    attention_mask = encoded["attention_mask"]
                    token_embeddings = outputs.last_hidden_state
                    mask = attention_mask.unsqueeze(-1).float()
                    embeddings = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

                vectors.extend(embeddings.cpu().numpy().astype("float32").tolist())
        return vectors
