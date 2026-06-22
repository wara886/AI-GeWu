"""
M3E-large embedding model (HuggingFace, local inference).
"""

import os
import sys
from typing import List

from .base import Embedder


class M3EEmbedder(Embedder):
    """moka-ai/m3e-large — local HuggingFace inference."""

    def __init__(
        self,
        model_name: str = "moka-ai/m3e-large",
        device: str = "cpu",
        normalize: bool = True,
    ):
        self._model_name = model_name
        self._device = device
        self._normalize = normalize
        self._model = None
        self._tokenizer = None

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
                "transformers is required for M3E. Install with: pip install transformers torch"
            )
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
        return "M3E-large"

    def embed(self, texts: List[str]) -> List[List[float]]:
        self._lazy_init()
        import torch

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
