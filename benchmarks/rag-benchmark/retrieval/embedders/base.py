"""
Abstract base class for all embedding models.
"""

from abc import ABC, abstractmethod
from typing import List


class Embedder(ABC):
    """Interface for text embedding models."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding vector dimension."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name for display/reporting."""
        ...

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a batch of texts.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors, each a list of floats of length `dimension`.
        """
        ...

    def embed_one(self, text: str) -> List[float]:
        """Embed a single text."""
        return self.embed([text])[0]
