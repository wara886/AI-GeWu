from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from internal.agent.intent_contract import CAPABILITY_ROUTES, PLANNER_ROUTES


Vector = Sequence[float]
EmbedFn = Callable[[str], Vector]


@dataclass(frozen=True)
class CapabilityCandidate:
    route: str
    domain: str
    request_kinds: tuple[str, ...]
    score: float
    channel: str
    required_slots: tuple[str, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return {
            "route": self.route,
            "domain": self.domain,
            "request_kinds": list(self.request_kinds),
            "score": round(max(0.0, min(1.0, float(self.score))), 4),
            "channel": self.channel,
            "required_slots": list(self.required_slots),
        }


class CapabilityRetriever:
    """Owner-independent capability recall used only by the read-only Shadow path."""

    def __init__(
        self,
        *,
        query_embed_fn: EmbedFn | None = None,
        document_embed_fn: EmbedFn | None = None,
        top_k: int = 4,
        minimum_score: float = 0.16,
    ) -> None:
        self.query_embed_fn = query_embed_fn
        self.document_embed_fn = document_embed_fn or query_embed_fn
        self.top_k = max(1, min(int(top_k or 4), len(PLANNER_ROUTES)))
        self.minimum_score = max(0.0, min(1.0, float(minimum_score)))
        self._document_vectors: dict[str, list[float]] = {}

    @property
    def embedding_enabled(self) -> bool:
        return self.query_embed_fn is not None and self.document_embed_fn is not None

    def retrieve(self, query: str) -> list[CapabilityCandidate]:
        text = str(query or "").strip()
        if not text:
            return []
        query_vector = self._embed(self.query_embed_fn, text) if self.embedding_enabled else []
        candidates: list[CapabilityCandidate] = []
        for route in sorted(PLANNER_ROUTES):
            capability = CAPABILITY_ROUTES[route]
            lexical_score, lexical_channel = _lexical_score(text, capability.embedding_phrases)
            embedding_score = 0.0
            if query_vector:
                document_vector = self._document_vectors.get(route)
                if document_vector is None:
                    document_vector = self._embed(
                        self.document_embed_fn,
                        " ".join(capability.embedding_phrases),
                    )
                    if document_vector:
                        self._document_vectors[route] = document_vector
                embedding_score = max(0.0, _cosine(query_vector, document_vector))
            score = max(lexical_score, embedding_score)
            if score < self.minimum_score:
                continue
            channel = "embedding" if embedding_score > lexical_score else lexical_channel
            candidates.append(CapabilityCandidate(
                route=route,
                domain=capability.domain,
                request_kinds=capability.request_kinds,
                score=score,
                channel=channel,
                required_slots=capability.required_slots,
            ))
        candidates.sort(key=lambda item: (-item.score, item.route))
        return candidates[: self.top_k]

    @staticmethod
    def _embed(embed_fn: EmbedFn | None, text: str) -> list[float]:
        if embed_fn is None:
            return []
        try:
            vector = [float(value) for value in embed_fn(text)]
        except Exception:
            return []
        return vector if vector and all(math.isfinite(value) for value in vector) else []


def _lexical_score(query: str, phrases: Iterable[str]) -> tuple[float, str]:
    compact_query = _compact(query)
    if not compact_query:
        return 0.0, "none"
    best = 0.0
    exact = False
    exact_hits = 0
    for phrase in phrases:
        compact_phrase = _compact(phrase)
        if not compact_phrase:
            continue
        if compact_phrase in compact_query:
            exact = True
            exact_hits += 1
            best = max(best, min(0.99, 0.88 + min(len(compact_phrase), 12) * 0.008))
            continue
        best = max(best, _jaccard(_ngrams(compact_query), _ngrams(compact_phrase)))
    if exact_hits > 1:
        best = min(0.99, best + 0.02 * (exact_hits - 1))
    return best, "keyword" if exact else "lexical_fallback"


def _compact(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value or "").lower())


def _ngrams(value: str, size: int = 2) -> set[str]:
    if len(value) <= size:
        return {value} if value else set()
    return {value[index:index + size] for index in range(len(value) - size + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _cosine(left: Vector, right: Vector) -> float:
    if not left or len(left) != len(right):
        return 0.0
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    if denominator <= 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / denominator


__all__ = ["CapabilityCandidate", "CapabilityRetriever"]
