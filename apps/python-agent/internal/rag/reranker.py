"""Optional local cross-encoder reranking for product RAG."""

from __future__ import annotations

import hashlib
import statistics
import os
import sys
import threading
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Sequence


class LocalRerankerError(RuntimeError):
    pass


class LocalCrossEncoderReranker:
    """Hugging Face sequence-classification reranker, loaded lazily."""

    def __init__(
        self,
        *,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        model_path: str,
        device: str = "auto",
        batch_size: int = 4,
        max_length: int = 512,
    ):
        self.model_id = str(model_id or "BAAI/bge-reranker-v2-m3").strip()
        self.model_path = model_path
        self.requested_device = device or "auto"
        self.batch_size = max(1, int(batch_size or 4))
        self.max_length = max(1, int(max_length or 512))
        self.device = "cpu"
        self._tokenizer = None
        self._model = None
        self._lock = threading.RLock()

    def identity(self) -> Dict[str, object]:
        path = Path(self.model_path).expanduser() if self.model_path else None
        config_hash = ""
        if path and (path / "config.json").is_file():
            config_hash = hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
        return {
            "model_id": self.model_id,
            "model_dir": path.name if path else "",
            "config_sha256": config_hash,
            "max_length": self.max_length,
            "device": self.device if self._model is not None else self.requested_device,
        }

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if sys.platform == "darwin" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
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
                raise LocalRerankerError("本地 reranker 需要配置 rag.reranker_model_path")
            path = Path(self.model_path).expanduser()
            if not path.exists():
                raise LocalRerankerError(f"本地 reranker 模型路径不存在: {path}")
            if not (path / "config.json").exists():
                raise LocalRerankerError(f"本地 reranker 模型缺少 config.json: {path}")
            has_weights = any((path / name).exists() for name in ("model.safetensors", "pytorch_model.bin"))
            if not has_weights:
                raise LocalRerankerError(f"本地 reranker 模型缺少权重文件: {path}")
            has_tokenizer = any(
                (path / name).exists()
                for name in ("tokenizer.json", "sentencepiece.bpe.model", "spiece.model", "vocab.txt")
            )
            if not has_tokenizer:
                raise LocalRerankerError(f"本地 reranker 模型缺少 tokenizer 文件: {path}")
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                raise LocalRerankerError("本地 reranker 需要安装 transformers 和 torch") from exc

            os.environ.setdefault("OMP_NUM_THREADS", "1")
            self.device = self._resolve_device(self.requested_device)
            tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                str(path),
                local_files_only=True,
                trust_remote_code=True,
            )
            model.eval()
            if self.device != "cpu":
                model = model.to(self.device)
            self._tokenizer = tokenizer
            self._model = model

    def score(self, query: str, pairs: Sequence[Dict]) -> List[float]:
        if not pairs:
            return []
        self._lazy_init()
        import torch

        with self._lock:
            scores: List[float] = []
            for start in range(0, len(pairs), self.batch_size):
                batch = list(pairs[start : start + self.batch_size])
                encoded = self._tokenizer(
                    [query] * len(batch),
                    [str(item.get("text") or item.get("content") or "") for item in batch],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                if self.device != "cpu":
                    encoded = {key: value.to(self.device) for key, value in encoded.items()}
                with torch.no_grad():
                    output = self._model(**encoded)
                    logits = output.logits
                    if logits.ndim == 2 and logits.shape[-1] > 1:
                        batch_scores = logits[:, -1]
                    else:
                        batch_scores = logits.reshape(-1)
                scores.extend(float(value) for value in batch_scores.detach().cpu().tolist())
            return scores


def metadata_context_text(row: Dict, neighbors_by_pg_id: Dict[int, List[Dict]], *, neighbor_chars: int = 240) -> str:
    """Build the same style of rerank input used by benchmark metadata_context mode."""
    lines = [
        f"Title: {row.get('title') or ''}",
        f"Source path: {row.get('source_path') or ''}",
        f"Language: {row.get('language') or ''}",
        f"Domain: {row.get('domain') or ''}",
    ]
    metadata = row.get("metadata") or {}
    section = row.get("section_title_path") or metadata.get("section_title_path") or row.get("section_heading") or ""
    if isinstance(section, list):
        section = " > ".join(str(item) for item in section)
    if section:
        lines.append(f"Section: {section}")
    lines = [line for line in lines if not line.endswith(": ")]
    lines.append(f"Chunk: {row.get('content') or row.get('text') or ''}")

    pg_id = row.get("pg_id")
    center_idx = row.get("chunk_idx")
    try:
        center_idx = int(center_idx)
    except (TypeError, ValueError):
        center_idx = None

    neighbors = neighbors_by_pg_id.get(int(pg_id), []) if pg_id is not None else []
    for neighbor in sorted(neighbors, key=lambda item: int(item.get("chunk_idx") or 0)):
        if neighbor.get("pg_id") == pg_id:
            continue
        text = str(neighbor.get("content") or "")[:neighbor_chars]
        if not text:
            continue
        offset = ""
        if center_idx is not None and neighbor.get("chunk_idx") is not None:
            try:
                offset = f" {int(neighbor.get('chunk_idx')) - center_idx}"
            except (TypeError, ValueError):
                offset = ""
        lines.append(f"Neighbor{offset}: {text}")

    parent_content = str(row.get("parent_content") or metadata.get("parent_content") or "")
    if parent_content:
        lines.append(f"Parent section: {parent_content[:neighbor_chars]}")
    return "\n".join(lines)


def rerank_results(
    query: str,
    rows: Sequence[Dict],
    reranker: LocalCrossEncoderReranker,
    *,
    top_k: int,
    scoring_rows: Sequence[Dict] | None = None,
    final_score_mode: str = "rerank",
    candidate_score_weight: float = 0.0,
    group_score_mode: str = "doc",
    group_score_weight: float = 0.0,
    group_score_top_n: int = 2,
    metadata_score_weight: float = 0.0,
) -> List[Dict]:
    if not rows:
        return []
    if final_score_mode not in {"rerank", "rerank_candidate_z", "rerank_candidate_group_z"}:
        raise LocalRerankerError(f"不支持的 reranker final score mode: {final_score_mode}")
    scoring = list(scoring_rows) if scoring_rows is not None else list(rows)
    scores = reranker.score(query, scoring)
    if len(scores) != len(rows):
        raise LocalRerankerError(f"reranker 返回 {len(scores)} 个分数，但候选数为 {len(rows)}")

    reranked: List[Dict] = []
    for row, scoring_row, score in zip(rows, scoring, scores):
        item = dict(row)
        item["pre_rerank_score"] = float(row.get("score", 0.0) or 0.0)
        item["rerank_score"] = float(score)
        scores_map = dict(row.get("scores") or {})
        scores_map["pre_rerank"] = item["pre_rerank_score"]
        scores_map["reranker"] = float(score)
        item["scores"] = scores_map
        item["score"] = float(score)
        if scoring_row.get("rerank_input_mode"):
            item["rerank_input_mode"] = scoring_row.get("rerank_input_mode")
        if scoring_row.get("rerank_input_sha256"):
            item["rerank_input_sha256"] = scoring_row.get("rerank_input_sha256")
        reranked.append(item)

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
            -float(item.get("score", 0.0) or 0.0),
            int(item.get("rank") or item.get("candidate_rank") or 0),
        )
    )
    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
    return reranked[:top_k]


def _z_scores(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    if len(values) == 1:
        return [0.0]
    mean = statistics.mean(values)
    stdev = statistics.pstdev(values) or 1.0
    return [(float(value) - mean) / stdev for value in values]


def _apply_final_scores(
    rows: List[Dict],
    *,
    final_score_mode: str,
    candidate_score_weight: float,
    group_score_mode: str,
    group_score_weight: float,
    group_score_top_n: int,
    metadata_score_weight: float,
) -> None:
    if final_score_mode == "rerank":
        for row in rows:
            row["score"] = float(row.get("rerank_score", 0.0) or 0.0)
            row["final_score_mode"] = "rerank"
            row["scores"]["final"] = row["score"]
        return

    rerank_z = _z_scores([float(row.get("rerank_score", 0.0) or 0.0) for row in rows])
    candidate_z = _z_scores([float(row.get("pre_rerank_score", 0.0) or 0.0) for row in rows])
    metadata_z = _z_scores([_metadata_score(row) for row in rows])
    base_scores = [rz + float(candidate_score_weight) * cz for rz, cz in zip(rerank_z, candidate_z)]
    group_scores = (
        _group_aggregate_scores(
            rows,
            base_scores,
            group_score_mode=group_score_mode,
            group_score_top_n=group_score_top_n,
        )
        if final_score_mode == "rerank_candidate_group_z"
        else [0.0 for _row in rows]
    )
    for row, rz, cz, mz, base_score, group_score in zip(
        rows,
        rerank_z,
        candidate_z,
        metadata_z,
        base_scores,
        group_scores,
    ):
        fused = base_score + float(group_score_weight) * group_score + float(metadata_score_weight) * mz
        row["rerank_score_z"] = rz
        row["candidate_score_z"] = cz
        row["metadata_score_z"] = mz
        row["group_score"] = group_score
        row["group_score_mode"] = group_score_mode
        row["group_score_weight"] = float(group_score_weight)
        row["group_score_top_n"] = int(group_score_top_n)
        row["metadata_score_weight"] = float(metadata_score_weight)
        row["final_score_mode"] = final_score_mode
        row["candidate_score_weight"] = float(candidate_score_weight)
        row["score"] = fused
        row["scores"]["final"] = fused
        row["scores"]["reranker_z"] = rz
        row["scores"]["pre_rerank_z"] = cz
        row["scores"]["metadata_z"] = mz
        row["scores"]["group"] = group_score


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
    if group_score_mode not in {"doc", "source", "parent", "section"}:
        raise LocalRerankerError(f"不支持的 reranker group score mode: {group_score_mode}")
    top_n = max(1, int(group_score_top_n))
    grouped: Dict[object, List[float]] = defaultdict(list)
    for row, score in zip(rows, base_scores):
        grouped[_group_key(row, group_score_mode)].append(float(score))
    group_values = {key: sum(sorted(values, reverse=True)[:top_n]) for key, values in grouped.items()}
    return [float(group_values.get(_group_key(row, group_score_mode), 0.0)) for row in rows]


def _group_key(row: Dict, group_score_mode: str):
    metadata = row.get("metadata") or {}
    if group_score_mode == "doc":
        return row.get("doc_id") or row.get("external_chunk_id") or row.get("pg_id")
    if group_score_mode == "source":
        return (
            row.get("logical_source_id")
            or metadata.get("logical_source_id")
            or row.get("source_url")
            or row.get("source_path")
            or row.get("doc_id")
            or row.get("external_chunk_id")
            or row.get("pg_id")
        )
    if group_score_mode == "parent":
        return (
            row.get("doc_id") or row.get("external_chunk_id") or row.get("pg_id"),
            row.get("parent_chunk_idx"),
        )
    if group_score_mode == "section":
        section = row.get("section_title_path") or metadata.get("section_title_path") or row.get("section_heading") or ""
        if isinstance(section, list):
            section = " > ".join(str(item) for item in section)
        return (row.get("doc_id") or row.get("external_chunk_id") or row.get("pg_id"), str(section))
    raise LocalRerankerError(f"不支持的 reranker group score mode: {group_score_mode}")


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
