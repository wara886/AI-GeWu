"""Cached listwise evidence reranking for benchmark validation and acceptance."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


PROMPT_VERSION = "listwise-evidence-v3-rank-signals"


def _dedupe_ranked(groups: Iterable[Sequence[Dict[str, Any]]], limit: int) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen = set()
    for group in groups:
        for candidate in group:
            chunk_id = str(candidate.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen:
                continue
            selected.append(candidate)
            seen.add(chunk_id)
            if len(selected) >= limit:
                return selected
    return selected


def _chunk_position(candidate: Dict[str, Any]) -> int:
    match = re.search(r"_(\d+)$", str(candidate.get("chunk_id") or ""))
    return int(match.group(1)) if match else 0


def build_candidate_pool(candidates: Sequence[Dict[str, Any]], limit: int = 80) -> List[Dict[str, Any]]:
    """Build a deterministic union of semantic, retrieval, and metadata leaders."""
    semantic = sorted(candidates, key=lambda row: float(row.get("rerank_score") or -1000), reverse=True)[:35]
    anchor_neighbors = []
    anchors = [candidate for candidate in semantic if candidate.get("candidate_source") == "retrieved"][:5]
    for anchor in anchors:
        source_id = str(anchor.get("chunk_id") or "")
        neighbors = [
            candidate for candidate in candidates
            if str(candidate.get("candidate_source_chunk_id") or "") == source_id
        ]
        neighbors.sort(key=lambda candidate: (
            abs(_chunk_position(candidate) - _chunk_position(anchor)),
            -float(candidate.get("rerank_score") or -1000),
        ))
        anchor_neighbors.extend(neighbors[:9])
    retrieval = sorted(candidates, key=lambda row: float(row.get("pre_score") or 0), reverse=True)[:20]
    metadata = sorted(candidates, key=lambda row: float(row.get("metadata_score") or 0), reverse=True)[:15]
    return _dedupe_ranked((semantic, anchor_neighbors, retrieval, metadata), max(10, int(limit)))


def _candidate_text(candidate: Dict[str, Any], max_chars: int = 520) -> str:
    metadata = candidate.get("metadata") or {}
    section = candidate.get("section_title_path") or metadata.get("section_title_path") or ""
    if isinstance(section, list):
        section = " > ".join(str(value) for value in section)
    parent = str(candidate.get("parent_content") or metadata.get("parent_content") or "")
    parent_excerpt = ""
    if parent:
        child = str(candidate.get("text") or "")
        anchor = child[:80]
        position = parent.find(anchor) if anchor else -1
        if position < 0:
            position = 0
        left = max(0, position - 180)
        parent_excerpt = parent[left:left + 560]
    parts = [
        f"title={candidate.get('title') or ''}",
        f"section={section}",
        f"path={candidate.get('source_path') or ''}",
        f"text={str(candidate.get('text') or '')[:max_chars]}",
        f"parent_context={parent_excerpt}",
    ]
    return " | ".join(part for part in parts if not part.endswith("="))


def build_prompt(query: str, pool: Sequence[Dict[str, Any]]) -> tuple[str, Dict[str, Dict[str, Any]]]:
    aliases = {f"c{index:03d}": candidate for index, candidate in enumerate(pool, start=1)}
    semantic_rank = {
        str(candidate.get("chunk_id")): index
        for index, candidate in enumerate(
            sorted(pool, key=lambda row: float(row.get("rerank_score") or -1000), reverse=True), start=1
        )
    }
    retrieval_rank = {
        str(candidate.get("chunk_id")): index
        for index, candidate in enumerate(
            sorted(pool, key=lambda row: float(row.get("pre_score") or 0), reverse=True), start=1
        )
    }
    metadata_rank = {
        str(candidate.get("chunk_id")): index
        for index, candidate in enumerate(
            sorted(pool, key=lambda row: float(row.get("metadata_score") or 0), reverse=True), start=1
        )
    }
    variant_rank = {
        str(candidate.get("chunk_id")): index
        for index, candidate in enumerate(
            sorted(pool, key=lambda row: float(row.get("variant_score") or 0), reverse=True), start=1
        )
    }
    rows = "\n".join(
        f"{alias}: semantic_rank={semantic_rank[str(candidate.get('chunk_id'))]} "
        f"retrieval_rank={retrieval_rank[str(candidate.get('chunk_id'))]} "
        f"metadata_rank={metadata_rank[str(candidate.get('chunk_id'))]} "
        f"variant_rank={variant_rank[str(candidate.get('chunk_id'))]} | {_candidate_text(candidate)}"
        for alias, candidate in aliases.items()
    )
    prompt = (
        "You are a technical evidence reranker. Rank the candidate chunks for answering the query. "
        "Prefer direct, authoritative evidence; include complementary chunks when the answer needs multiple facts. "
        "The four input ranks are weak retrieval signals: use them to break uncertainty, but override them when "
        "a lower-ranked chunk contains more direct evidence. Do not reward a chunk merely because it shares a "
        "product name. Return strict JSON only as "
        '{"ranking":["c001","c002",...]} with exactly 10 unique IDs.\n'
        f"Query: {query}\nCandidates:\n{rows}"
    )
    return prompt, aliases


def parse_ranking(content: str, aliases: Dict[str, Dict[str, Any]]) -> List[str]:
    candidates = [content.strip()]
    candidates.extend(
        match.group(1).strip()
        for match in re.finditer(r"```(?:json)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    )
    ranking: List[str] = []
    for candidate in reversed(candidates):
        try:
            raw = json.loads(candidate).get("ranking", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        if not isinstance(raw, list):
            continue
        for alias in raw:
            alias = str(alias)
            if alias in aliases and alias not in ranking:
                ranking.append(alias)
            if len(ranking) >= 10:
                break
        if ranking:
            return ranking
    return []


def apply_ranking(
    ranking: Sequence[str],
    aliases: Dict[str, Dict[str, Any]],
    fallback: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    selected = [aliases[alias] for alias in ranking if alias in aliases]
    return _dedupe_ranked((selected, fallback), len(fallback))


class CachedListwiseReranker:
    def __init__(self, client, model: str, cache_path: str | Path):
        self.client = client
        self.model = model
        self.cache_path = Path(cache_path)
        self._cache = self._load()

    def _load(self) -> Dict[str, List[str]]:
        if not self.cache_path.exists():
            return {}
        rows = {}
        with self.cache_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    rows[str(row["key"])] = [str(value) for value in row.get("ranking", [])]
        return rows

    def _key(self, query: str, pool: Sequence[Dict[str, Any]], prompt: str) -> str:
        payload = {
            "prompt_version": PROMPT_VERSION,
            "model": self.model,
            "query": query,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "candidates": [
                [candidate.get("chunk_id"), hashlib.sha256(_candidate_text(candidate).encode()).hexdigest()]
                for candidate in pool
            ],
        }
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def rerank(self, query: str, candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        fallback = sorted(candidates, key=lambda row: float(row.get("rerank_score") or -1000), reverse=True)
        pool = build_candidate_pool(candidates)
        prompt, aliases = build_prompt(query, pool)
        key = self._key(query, pool, prompt)
        ranking = self._cache.get(key)
        if ranking is None:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Return strict JSON technical evidence rankings."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=512,
                response_format={"type": "json_object"},
            )
            ranking = parse_ranking(str(response.choices[0].message.content or ""), aliases)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "key": key,
                    "prompt_version": PROMPT_VERSION,
                    "model": self.model,
                    "ranking": ranking,
                }, ensure_ascii=False) + "\n")
            self._cache[key] = ranking
        return apply_ranking(ranking, aliases, fallback)
