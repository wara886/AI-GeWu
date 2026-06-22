"""
Doubao-Embedding-Large via Volcengine Ark API (OpenAI-compatible).

Note (2026-06): Doubao-Embedding-Large text models are in "Retiring" status.
If unavailable, fall back to doubao-embedding-vision-250615 which also handles text
embeddings and is still active on the platform.
"""

from typing import List, Optional
from openai import OpenAI

from .base import Embedder


class DoubaoEmbedder(Embedder):
    """Doubao embedding model via Volcengine Ark API."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        endpoint_id: str,
        dimension: int = 2048,
    ):
        self._api_key = api_key
        self._endpoint_id = endpoint_id
        self._dimension = dimension
        self._client = OpenAI(
            api_key=api_key,
            base_url=api_base.rstrip("/"),  # e.g. https://ark.cn-beijing.volces.com/api/v3
        )

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return f"Doubao-Embedding({self._endpoint_id})"

    def embed(self, texts: List[str]) -> List[List[float]]:
        # Uses standard OpenAI-compatible embeddings API
        # POST /api/v3/embeddings with model=endpoint_id
        response = self._client.embeddings.create(
            model=self._endpoint_id,
            input=texts,
        )
        # Sort by index to preserve order
        sorted_embeddings = sorted(
            response.data, key=lambda x: x.index
        )
        return [e.embedding for e in sorted_embeddings]
