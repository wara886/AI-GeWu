"""Cross-encoder reranking utilities for retrieval experiments."""

from __future__ import annotations

import atexit
import hashlib
import json
import multiprocessing
import traceback
from pathlib import Path
from collections import defaultdict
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
    scoring_results: Optional[Sequence[Dict]] = None,
    final_score_mode: str = "rerank",
    candidate_score_weight: float = 0.0,
    group_score_mode: str = "doc",
    group_score_weight: float = 0.0,
    group_score_top_n: int = 2,
    metadata_score_weight: float = 0.0,
) -> List[Dict]:
    """Rerank candidate results with a cross-encoder style scorer."""
    if not results:
        return []
    if final_score_mode not in {"rerank", "rerank_candidate_z", "rerank_candidate_group_z"}:
        raise ValueError(f"unsupported final score mode: {final_score_mode}")

    scoring_pairs = scoring_results if scoring_results is not None else results
    scores = reranker.score(query, scoring_pairs)
    if len(scores) != len(results):
        raise ValueError(
            f"reranker returned {len(scores)} scores for {len(results)} results"
        )

    reranked = []
    for index, (item, rerank_score) in enumerate(zip(results, scores)):
        row = dict(item)
        scoring_item = scoring_pairs[index]
        for key in ("rerank_input_mode", "rerank_input_sha256"):
            if key in scoring_item:
                row[key] = scoring_item[key]
        original_score = float(item.get("score", 0.0))
        row["pre_rerank_score"] = original_score
        row["rerank_score"] = float(rerank_score)
        row_scores = dict(item.get("scores") or {})
        row_scores["pre_rerank"] = original_score
        row_scores["reranker"] = float(rerank_score)
        row["scores"] = row_scores
        reranked.append(row)

    _apply_final_scores(
        reranked,
        final_score_mode=final_score_mode,
        candidate_score_weight=float(candidate_score_weight),
        group_score_mode=group_score_mode,
        group_score_weight=float(group_score_weight),
        group_score_top_n=int(group_score_top_n),
        metadata_score_weight=float(metadata_score_weight),
    )
    reranked.sort(
        key=lambda item: (
            -float(item["score"]),
            int(item.get("rank") or item.get("candidate_rank") or 0),
        )
    )
    if top_k is not None:
        reranked = reranked[:top_k]
    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
    return reranked


def _apply_final_scores(
    rows: List[Dict],
    *,
    final_score_mode: str,
    candidate_score_weight: float,
    group_score_mode: str = "doc",
    group_score_weight: float = 0.0,
    group_score_top_n: int = 2,
    metadata_score_weight: float = 0.0,
) -> None:
    if final_score_mode == "rerank":
        for row in rows:
            row["score"] = row["rerank_score"]
            row["final_score_mode"] = "rerank"
            row["scores"]["final"] = row["rerank_score"]
        return

    rerank_z = _z_scores([float(row.get("rerank_score", 0.0)) for row in rows])
    candidate_z = _z_scores([float(row.get("pre_rerank_score", 0.0)) for row in rows])
    metadata_z = _z_scores([_metadata_score(row) for row in rows])
    base_scores = [
        rerank_score_z + candidate_score_weight * candidate_score_z
        for rerank_score_z, candidate_score_z in zip(rerank_z, candidate_z)
    ]
    group_scores = _group_aggregate_scores(
        rows,
        base_scores,
        group_score_mode=group_score_mode,
        group_score_top_n=group_score_top_n,
    ) if final_score_mode == "rerank_candidate_group_z" else [0.0 for _ in rows]

    for row, rerank_score_z, candidate_score_z, metadata_score_z, base_score, group_score in zip(
        rows,
        rerank_z,
        candidate_z,
        metadata_z,
        base_scores,
        group_scores,
    ):
        final_score = (
            base_score
            + group_score_weight * group_score
            + float(metadata_score_weight) * metadata_score_z
        )
        row["score"] = final_score
        row["final_score_mode"] = final_score_mode
        row["rerank_score_z"] = rerank_score_z
        row["pre_rerank_score_z"] = candidate_score_z
        row["metadata_score_z"] = metadata_score_z
        row["group_score"] = group_score
        row["group_score_mode"] = group_score_mode
        row["group_score_weight"] = group_score_weight
        row["group_score_top_n"] = group_score_top_n
        row["candidate_score_weight"] = candidate_score_weight
        row["metadata_score_weight"] = float(metadata_score_weight)
        row["scores"]["final"] = final_score
        row["scores"]["reranker_z"] = rerank_score_z
        row["scores"]["pre_rerank_z"] = candidate_score_z
        row["scores"]["metadata_z"] = metadata_score_z
        row["scores"]["group"] = group_score


def _z_scores(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    stdev = variance ** 0.5
    if stdev == 0:
        return [0.0 for _ in values]
    return [(value - mean) / stdev for value in values]


def _metadata_score(row: Dict) -> float:
    value = row.get("metadata_score")
    if value is None:
        value = (row.get("scores") or {}).get("metadata")
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _group_aggregate_scores(
    rows: Sequence[Dict],
    base_scores: Sequence[float],
    *,
    group_score_mode: str,
    group_score_top_n: int,
) -> List[float]:
    if group_score_mode not in {"doc", "parent", "section"}:
        raise ValueError(f"unsupported group score mode: {group_score_mode}")
    top_n = max(1, int(group_score_top_n))
    grouped: Dict[object, List[float]] = defaultdict(list)
    for row, score in zip(rows, base_scores):
        grouped[_group_key(row, group_score_mode)].append(float(score))
    group_values = {
        key: sum(sorted(values, reverse=True)[:top_n])
        for key, values in grouped.items()
    }
    return [
        float(group_values.get(_group_key(row, group_score_mode), 0.0))
        for row in rows
    ]


def _group_key(row: Dict, group_score_mode: str):
    if group_score_mode == "doc":
        return row.get("doc_id") or row.get("chunk_id")
    if group_score_mode == "parent":
        parent_idx = row.get("parent_chunk_idx")
        metadata = row.get("metadata") or {}
        if parent_idx is None:
            parent_idx = metadata.get("parent_chunk_idx")
        return (row.get("doc_id") or row.get("chunk_id"), parent_idx)
    if group_score_mode == "section":
        section = (
            row.get("section_title_path")
            or (row.get("metadata") or {}).get("section_title_path")
            or row.get("section_heading")
            or ""
        )
        if isinstance(section, list):
            section = " > ".join(str(item) for item in section)
        return (row.get("doc_id") or row.get("chunk_id"), str(section))
    raise ValueError(f"unsupported group score mode: {group_score_mode}")


def _query_sha256(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def _display_path(path: Path) -> str:
    parts = path.parts
    if "data" in parts:
        return Path(*parts[parts.index("data"):]).as_posix()
    return path.as_posix()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RerankScoreCache:
    """Small JSONL score cache keyed by query, chunk, model, and max length."""

    def __init__(self, path: str | Path, *, readonly: bool = False):
        self.path = Path(path)
        self.readonly = bool(readonly)
        self._scores: Dict[tuple[str, str, str, int, str], float] = {}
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
                    str(row.get("input_sha256") or ""),
                )
                if key[0] and key[1] and key[2]:
                    self._scores[key] = float(row["score"])

    def _key(
        self,
        query: str,
        chunk_id: str,
        model: str,
        max_length: int,
        input_sha256: str = "",
    ) -> tuple[str, str, str, int, str]:
        return (_query_sha256(query), chunk_id, model, int(max_length), input_sha256)

    def get(
        self,
        query: str,
        chunk_id: str,
        model: str,
        max_length: int,
        input_sha256: str = "",
    ) -> Optional[float]:
        key = self._key(query, chunk_id, model, max_length, input_sha256)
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
        input_sha256: str = "",
    ) -> None:
        if self.readonly:
            return
        key = self._key(query, chunk_id, model, max_length, input_sha256)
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
                "input_sha256": input_sha256,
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


def rerank_score_coverage(
    rows: Sequence[Dict],
    *,
    score_key: str = "rerank_score",
    missing_floor: float = -999.0,
) -> Dict[str, float | int]:
    """Report whether every candidate has a real reranker score."""
    total = len(rows)
    scored = 0
    for row in rows:
        value = row.get(score_key)
        try:
            is_scored = value is not None and float(value) > float(missing_floor)
        except (TypeError, ValueError):
            is_scored = False
        scored += int(is_scored)
    return {
        "total": total,
        "scored": scored,
        "missing": total - scored,
        "coverage": (scored / total) if total else 1.0,
    }


def require_complete_rerank_scores(rows: Sequence[Dict], *, context: str = "candidates") -> None:
    coverage = rerank_score_coverage(rows)
    if int(coverage["missing"]) > 0:
        raise ValueError(
            f"{context}: reranker score coverage is {coverage['scored']}/{coverage['total']}; "
            "fill the model-specific cache before evaluating"
        )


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
            input_sha256 = str(item.get("rerank_input_sha256") or "")
            cached = self._cache.get(
                query,
                chunk_id,
                self.model_name,
                self.max_length,
                input_sha256,
            )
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
                    input_sha256 = str(item.get("rerank_input_sha256") or "")
                    self._cache.put(
                        query,
                        chunk_id,
                        self.model_name,
                        self.max_length,
                        value,
                        input_sha256,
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
        input_mode: str = "raw",
        chunks: Optional[Sequence[Dict]] = None,
        input_neighbor_window: int = 1,
        final_score_mode: str = "rerank",
        candidate_score_weight: float = 0.0,
        group_score_mode: str = "doc",
        group_score_weight: float = 0.0,
        group_score_top_n: int = 2,
        metadata_score_weight: float = 0.0,
    ):
        if input_mode not in {"raw", "metadata_context"}:
            raise ValueError(f"unsupported rerank input mode: {input_mode}")
        if final_score_mode not in {"rerank", "rerank_candidate_z", "rerank_candidate_group_z"}:
            raise ValueError(f"unsupported final score mode: {final_score_mode}")
        self._base = base_retriever
        self._reranker = (
            CachedReranker(reranker, score_cache_path, readonly=cache_readonly)
            if score_cache_path
            else reranker
        )
        self._candidate_top_k = int(candidate_top_k)
        self._input_mode = input_mode
        self._input_neighbor_window = max(0, int(input_neighbor_window))
        self._final_score_mode = final_score_mode
        self._candidate_score_weight = float(candidate_score_weight)
        self._group_score_mode = group_score_mode
        self._group_score_weight = float(group_score_weight)
        self._group_score_top_n = int(group_score_top_n)
        self._metadata_score_weight = float(metadata_score_weight)
        self._chunks_by_id = {str(chunk.get("chunk_id")): chunk for chunk in (chunks or [])}
        self._chunks_by_doc: Dict[str, List[Dict]] = defaultdict(list)
        for chunk in chunks or []:
            doc_id = str(chunk.get("doc_id") or "")
            if doc_id:
                self._chunks_by_doc[doc_id].append(chunk)
        for doc_chunks in self._chunks_by_doc.values():
            doc_chunks.sort(key=_chunk_sort_key)

    @property
    def name(self) -> str:
        suffix = ""
        if self._final_score_mode != "rerank":
            suffix = f",final={self._final_score_mode},cw={self._candidate_score_weight:g}"
            if self._final_score_mode == "rerank_candidate_group_z":
                suffix += (
                    f",group={self._group_score_mode},"
                    f"gw={self._group_score_weight:g},gtop{self._group_score_top_n}"
                )
            if self._metadata_score_weight:
                suffix += f",mw={self._metadata_score_weight:g}"
        return (
            f"Rerank({self._base.name}+{self._reranker.name},"
            f"top{self._candidate_top_k}{suffix})"
        )

    @property
    def embedder_name(self) -> str:
        return getattr(self._base, "embedder_name", self.name)

    @property
    def cache_stats(self) -> Optional[Dict[str, int | str]]:
        return getattr(self._reranker, "cache_stats", None)

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        candidate_k = max(top_k, self._candidate_top_k)
        candidates = self._base.search(query, top_k=candidate_k)
        scoring_candidates = self._format_candidates_for_scoring(candidates)
        return rerank_results(
            query,
            candidates,
            self._reranker,
            top_k=top_k,
            scoring_results=scoring_candidates,
            final_score_mode=self._final_score_mode,
            candidate_score_weight=self._candidate_score_weight,
            group_score_mode=self._group_score_mode,
            group_score_weight=self._group_score_weight,
            group_score_top_n=self._group_score_top_n,
            metadata_score_weight=self._metadata_score_weight,
        )

    def _format_candidates_for_scoring(self, candidates: Sequence[Dict]) -> List[Dict]:
        if self._input_mode == "raw":
            return list(candidates)
        formatted = []
        for candidate in candidates:
            text = metadata_context_text(
                candidate,
                self._chunks_by_id,
                self._chunks_by_doc,
                neighbor_window=self._input_neighbor_window,
            )
            row = dict(candidate)
            row["text"] = text
            row["rerank_input_mode"] = self._input_mode
            row["rerank_input_sha256"] = text_sha256(text)
            formatted.append(row)
        return formatted


def _chunk_sort_key(chunk: Dict) -> tuple[int, str]:
    metadata = chunk.get("metadata") or {}
    try:
        start = int(metadata.get("chunk_start", metadata.get("chunk_index", 0)) or 0)
    except (TypeError, ValueError):
        start = 0
    return start, str(chunk.get("chunk_id") or "")


def metadata_context_text(
    candidate: Dict,
    chunks_by_id: Dict[str, Dict],
    chunks_by_doc: Dict[str, List[Dict]],
    *,
    neighbor_window: int = 1,
    neighbor_chars: int = 240,
) -> str:
    chunk_id = str(candidate.get("chunk_id") or "")
    chunk = chunks_by_id.get(chunk_id, candidate)
    doc_id = str(chunk.get("doc_id") or candidate.get("doc_id") or "")
    lines = [
        f"Title: {chunk.get('title') or candidate.get('title') or ''}",
        f"Source path: {chunk.get('source_path') or candidate.get('source_path') or ''}",
        f"Language: {chunk.get('language') or candidate.get('language') or ''}",
        f"Domain: {chunk.get('domain') or candidate.get('domain') or ''}",
    ]
    section_path = chunk.get("section_title_path") or candidate.get("section_title_path") or []
    if section_path:
        lines.append("Section: " + " > ".join(str(item) for item in section_path))
    lines = [line for line in lines if not line.endswith(": ")]

    doc_chunks = chunks_by_doc.get(doc_id) or []
    center_index = None
    for index, item in enumerate(doc_chunks):
        if item.get("chunk_id") == chunk_id:
            center_index = index
            break
    main_text = str(chunk.get("text") or candidate.get("text") or "")
    lines.append(f"Chunk: {main_text}")

    if center_index is not None:
        left = max(0, center_index - int(neighbor_window))
        right = min(len(doc_chunks), center_index + int(neighbor_window) + 1)
        for index in range(left, right):
            if index == center_index:
                continue
            offset = index - center_index
            neighbor_text = str(doc_chunks[index].get("text") or "")[:neighbor_chars]
            if neighbor_text:
                lines.append(f"Neighbor {offset}: {neighbor_text}")

    parent_content = str(chunk.get("parent_content") or candidate.get("parent_content") or "")
    if parent_content:
        lines.append(f"Parent section: {parent_content[:neighbor_chars]}")
    return "\n".join(lines)


# Backwards-compatible aliases for older experiment imports.
_metadata_context_text = metadata_context_text
text_sha256 = _text_sha256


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
