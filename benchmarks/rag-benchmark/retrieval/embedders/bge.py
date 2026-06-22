"""BGE embedding model (HuggingFace, local inference)."""

import os
import sys
from typing import List, Optional

from .base import Embedder


class BGEEmbedder(Embedder):
    """BAAI/bge-m3 by default, with model name configurable for experiments."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "auto",
        normalize: bool = True,
        hf_mirror: str = "",
    ):
        self._model_name = model_name
        self._requested_device = device
        self._device = "cpu"
        self._normalize = normalize
        self._model = None
        self._tokenizer = None
        if hf_mirror:
            os.environ["HF_ENDPOINT"] = hf_mirror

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
        if sys.platform == "darwin" and "faiss" in sys.modules:
            # FAISS and PyTorch can otherwise crash in OpenMP on macOS arm64.
            os.environ["OMP_NUM_THREADS"] = "1"
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers is required for BGE. Install with: pip install transformers torch"
            )
        self._device = self._resolve_device(self._requested_device)
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModel.from_pretrained(self._model_name)
        self._model.eval()
        if self._device != "cpu":
            self._model = self._model.to(self._device)

    @property
    def dimension(self) -> int:
        return 1024

    @property
    def name(self) -> str:
        return self._model_name.rsplit("/", 1)[-1]

    def embed(self, texts: List[str]) -> List[List[float]]:
        self._lazy_init()
        import torch

        # BGE expects prefix "为这个句子生成表示以用于检索相关文档：" for queries,
        # but for corpus indexing we don't add prefix
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        if self._device != "cpu":
            encoded = {k: v.to(self._device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self._model(**encoded)
            # Mean pooling
            attention_mask = encoded["attention_mask"]
            token_embeddings = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            embeddings = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1)

        vectors = embeddings.cpu().numpy().tolist()

        if self._normalize:
            import numpy as np
            arr = np.array(vectors, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vectors = (arr / norms).tolist()

        return vectors

    def embed_one(self, text: str) -> List[float]:
        query = f"为这个句子生成表示以用于检索相关文章：{text}"
        return self.embed([query])[0]
