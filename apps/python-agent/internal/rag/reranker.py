"""Optional local cross-encoder reranking for product RAG."""

from __future__ import annotations

import hashlib
import statistics
import os
import sys
import threading
from pathlib import Path
from typing import Dict, List, Sequence


class LocalRerankerError(RuntimeError):
    pass


class LocalCrossEncoderReranker:
    """Hugging Face sequence-classification reranker, loaded lazily."""

    def __init__(
        self,
        *,
        model_path: str,
        device: str = "auto",
        batch_size: int = 4,
        max_length: int = 512,
    ):
        self.model_path = model_path
        self.requested_device = device or "auto"
        self.batch_size = max(1, int(batch_size or 4))
        self.max_length = max(1, int(max_length or 512))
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
    lines = [line for line in lines if not line.endswith(": ")]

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

    lines.append(f"Chunk: {row.get('content') or ''}")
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
) -> List[Dict]:
    if not rows:
        return []
    scoring = list(scoring_rows) if scoring_rows is not None else list(rows)
    scores = reranker.score(query, scoring)
    if len(scores) != len(rows):
        raise LocalRerankerError(f"reranker 返回 {len(scores)} 个分数，但候选数为 {len(rows)}")

    reranked: List[Dict] = []
    for row, scoring_row, score in zip(rows, scoring, scores):
        item = dict(row)
        item["pre_rerank_score"] = float(row.get("score", 0.0) or 0.0)
        item["rerank_score"] = float(score)
        item["score"] = float(score)
        if scoring_row.get("rerank_input_mode"):
            item["rerank_input_mode"] = scoring_row.get("rerank_input_mode")
        if scoring_row.get("rerank_input_sha256"):
            item["rerank_input_sha256"] = scoring_row.get("rerank_input_sha256")
        reranked.append(item)

    if final_score_mode == "rerank_candidate_z" and candidate_score_weight > 0:
        _apply_candidate_score_fusion(reranked, candidate_score_weight)

    reranked.sort(key=lambda item: float(item.get("score", 0.0) or 0.0), reverse=True)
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


def _apply_candidate_score_fusion(rows: List[Dict], candidate_score_weight: float) -> None:
    rerank_z = _z_scores([float(row.get("rerank_score", 0.0) or 0.0) for row in rows])
    candidate_z = _z_scores([float(row.get("pre_rerank_score", 0.0) or 0.0) for row in rows])
    for row, rz, cz in zip(rows, rerank_z, candidate_z):
        fused = rz + float(candidate_score_weight) * cz
        row["rerank_score_z"] = rz
        row["candidate_score_z"] = cz
        row["final_score_mode"] = "rerank_candidate_z"
        row["candidate_score_weight"] = float(candidate_score_weight)
        row["score"] = fused


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
