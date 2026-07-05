# rag — 检索增强生成（RAG）：Milvus 语义 + ES BM25 + RRF 融合
import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from config.config import APIConfig
from internal.infra.infra import Infrastructure
from internal.llm.llm import Client as LLMClient
from internal.llm.llm import Message
from internal.rag.kg import KGStore
from internal.rag.reranker import (
    LocalCrossEncoderReranker,
    LocalRerankerError,
    metadata_context_text,
    rerank_results,
    text_sha256,
)

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    id: int
    content: str
    parent_id: int = -1


class TextSplitter:
    """按字符窗口切分文本。"""

    def __init__(self, chunk_size: int = 200, overlap: int = 50):
        self.chunk_size = max(1, chunk_size)
        self.overlap = max(0, min(overlap, self.chunk_size - 1))

    def split(self, text: str) -> List[Chunk]:
        if not text:
            return []
        step = self.chunk_size - self.overlap
        chunks: List[Chunk] = []
        idx = 0
        i = 0
        while i < len(text):
            end = min(i + self.chunk_size, len(text))
            chunks.append(Chunk(id=idx, content=text[i:end]))
            idx += 1
            if end >= len(text):
                break
            i += step
        return chunks


class Engine:
    """RAG 引擎：切分 → 入库（PG/Milvus/ES） → 检索（RRF 融合） → LLM 合成。"""

    def __init__(self, cfg: APIConfig, inf: Infrastructure, llm: Optional[LLMClient] = None):
        self.cfg = cfg
        self.inf = inf
        self.splitter = TextSplitter(cfg.chunk_size, cfg.chunk_overlap)
        self.parent_splitter = TextSplitter(
            getattr(cfg, "parent_chunk_size", max(cfg.chunk_size * 4, 600)),
            getattr(cfg, "parent_chunk_overlap", cfg.chunk_overlap * 2),
        )
        self.loaded = False
        self._generate_fn: Optional[Callable[[str, str], str]] = None
        # 复用 agent 注入的 LLM 客户端，避免重复实例
        self._llm = llm if llm is not None else LLMClient(cfg)
        self._reranker: Optional[LocalCrossEncoderReranker] = None
        self.kg = KGStore(inf, cfg, self._llm_for_aux)
        self._check_existing_chunks()

    def set_generate_fn(self, fn: Callable[[str, str], str]):
        self._generate_fn = fn

    def _llm_for_aux(self, system_prompt: str, user_msg: str) -> str:
        return self._llm.chat([Message(role="user", content=user_msg)], system_prompt=system_prompt)

    def _check_existing_chunks(self):
        try:
            if self.inf.ready.postgresql == "connected" and self.inf.count_rag_chunks() > 0:
                self.loaded = True
                logger.info("✅ 检测到知识库中已有文档")
        except Exception as e:
            logger.error("检查知识库文档失败: %s", e)

    # ── 入库 ────────────────────────────────────────────────────────────────

    def ingest(self, doc: str) -> int:
        parents = self.parent_splitter.split(doc)
        chunks: List[Chunk] = []
        parent_contents: List[str] = []
        parent_ids: List[int] = []
        for parent in parents:
            for child in self.splitter.split(parent.content):
                child.id = len(chunks)
                child.parent_id = parent.id
                chunks.append(child)
                parent_contents.append(parent.content)
                parent_ids.append(parent.id)
        if not chunks:
            return 0

        contents = [c.content for c in chunks]
        embeddings = [self._llm.embed(content) for content in contents]

        pg_ids: List[int] = []
        valid_contents: List[str] = []
        valid_embeddings: List[List[float]] = []
        doc_hash = hashlib.sha256(doc.encode("utf-8")).hexdigest()[:16]
        indexed_rows: List[dict] = []
        for i, chunk in enumerate(chunks):
            external_chunk_id = f"{doc_hash}_{i:06d}"
            pg_id = self.inf.save_rag_chunk(
                doc_hash,
                i,
                chunk.content,
                json.dumps(embeddings[i]),
                external_chunk_id=external_chunk_id,
                doc_id=doc_hash,
                title="Uploaded Document",
                source_path="upload",
                parent_content=parent_contents[i],
                parent_chunk_idx=parent_ids[i],
            )
            if pg_id > 0:
                pg_ids.append(pg_id)
                valid_contents.append(chunk.content)
                valid_embeddings.append(embeddings[i])
                indexed_rows.append({
                    "pg_id": pg_id,
                    "content": chunk.content,
                    "chunk_idx": i,
                    "external_chunk_id": external_chunk_id,
                    "doc_id": doc_hash,
                    "title": "Uploaded Document",
                    "source_path": "upload",
                    "parent_content": parent_contents[i],
                    "parent_chunk_idx": parent_ids[i],
                })

        # 仅在 Milvus 真实连接 + embedding 维度匹配时才插入
        if (
            self.inf.ready.milvus == "connected"
            and pg_ids
            and self._llm.cfg.is_real_embedding()
            and valid_embeddings
            and len(valid_embeddings[0]) == self.cfg.rag_milvus_dim
        ):
            self.inf.insert_rag_chunks(pg_ids, valid_contents, valid_embeddings, metadata_rows=indexed_rows)

        for i, pg_id in enumerate(pg_ids):
            meta = indexed_rows[i]
            self.inf.index_rag_chunk(
                pg_id,
                valid_contents[i],
                doc_hash,
                i,
                external_chunk_id=meta["external_chunk_id"],
                doc_id=meta["doc_id"],
                title=meta["title"],
                source_path=meta["source_path"],
            )

        if self.kg.available() and indexed_rows:
            threading.Thread(
                target=self.kg.index_document,
                args=(doc_hash, indexed_rows),
                daemon=True,
            ).start()

        self.loaded = True
        self.inf.publish_event("rag.ingest", json.dumps({
            "chunk_count": len(chunks),
            "parent_count": len(parents),
        }))
        return len(chunks)

    # ── 检索 ────────────────────────────────────────────────────────────────

    def query(self, question: str) -> Tuple[str, List[dict]]:
        if self.inf.ready.postgresql != "connected":
            return "PostgreSQL 未连接，无法查询知识库。", []

        top_k = max(1, self.cfg.top_k)
        context_top_k = max(top_k, int(getattr(self.cfg, "rag_context_top_k", 8) or 8))
        fetch_multiplier = max(2, int(getattr(self.cfg, "rag_fetch_multiplier", 5) or 5))
        candidate_top_k = max(context_top_k * fetch_multiplier, top_k * fetch_multiplier)

        queries = self._rewrite_queries(question)
        fused_candidates = self._search_multi(queries, candidate_top_k)
        expanded_top_k = context_top_k
        if getattr(self.cfg, "rag_rerank_enabled", False):
            expanded_top_k = max(
                context_top_k,
                int(getattr(self.cfg, "rag_reranker_candidate_top_k", 20) or 20),
            )
        fused = self._expand_doc_window(fused_candidates, expanded_top_k)
        fused = self._rerank(question, fused, context_top_k)
        if not fused:
            return "知识库中未找到相关内容。", []

        context = self._build_context(fused)
        if not context:
            return "知识库中未找到相关内容。", []

        if self._generate_fn:
            system_prompt = (
                "你是一个基于知识库回答问题的助手。请仅根据提供的上下文内容回答问题，"
                "不要编造信息。如果上下文不足以回答，请说明。"
            )
            user_msg = f"上下文：\n{context}\n\n问题：{question}"
            return self._generate_fn(system_prompt, user_msg), fused

        return f"【知识库检索结果】\n{context}", fused

    def _search_multi(self, queries: List[str], top_k: int) -> List[dict]:
        merged: Dict[str, dict] = {}
        scores: Dict[str, float] = {}
        k = self.cfg.rrf_constant_k if self.cfg.rrf_constant_k > 0 else 60
        for query in queries or []:
            per_query = self._search_one(query, top_k)
            for rank, item in enumerate(per_query):
                key = self._rrf_key(item)
                if not key:
                    continue
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
                if key not in merged:
                    merged[key] = dict(item)
                else:
                    self._fill_missing_metadata(merged[key], item)
                    merged[key]["source"] = self._merge_source(merged[key].get("source"), item.get("source"))
        for key, item in merged.items():
            item["score"] = scores[key]
        out = sorted(merged.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)
        return out[:top_k]

    def _search_one(self, query: str, top_k: int) -> List[dict]:
        milvus_results: List[dict] = []
        if self.inf.ready.milvus == "connected" and self._llm.cfg.is_real_embedding():
            try:
                query_emb = self._llm.embed(query, purpose="query")
                if query_emb and len(query_emb) == self.cfg.rag_milvus_dim:
                    milvus_results = self.inf.milvus_search_with_scores(
                        "rag_embeddings", query_emb, top_k
                    )
            except Exception as e:
                logger.warning("⚠️  Milvus 语义检索失败: %s", e)

        es_results: List[dict] = []
        if self.inf.ready.elasticsearch == "connected":
            es_results = self.inf.search_rag_chunks(query, top_k)

        kg_results: List[dict] = []
        kg = getattr(self, "kg", None)
        if kg is not None and kg.available():
            kg_results = self.kg.search(query, top_k)

        return self._rrf_fuse(milvus_results, es_results, top_k=top_k, kg_results=kg_results)

    def _rrf_fuse(
        self,
        milvus_results: List[dict],
        es_results: List[dict],
        top_k: int,
        kg_results: Optional[List[dict]] = None,
    ) -> List[dict]:
        """Reciprocal Rank Fusion: score(d) = Σ 1/(k + rank_i(d))。"""
        k = self.cfg.rrf_constant_k if self.cfg.rrf_constant_k > 0 else 60

        merged: Dict[str, dict] = {}
        scores: Dict[str, float] = {}

        def _result_row(item: dict, source: str) -> dict:
            row = {
                "pg_id": item.get("pg_id"),
                "content": item.get("content", ""),
                "score": 0.0,
                "source": source,
            }
            for field in (
                "external_chunk_id",
                "doc_id",
                "title",
                "source_path",
                "source_url",
                "language",
                "domain",
                "chunk_idx",
                "parent_content",
                "parent_chunk_idx",
            ):
                if item.get(field) is not None and item.get(field) != "":
                    row[field] = item.get(field)
            return row

        dense_weight = float(getattr(self.cfg, "semantic_weight", 1.0) or 1.0)
        bm25_weight = float(getattr(self.cfg, "bm25_weight", 1.0) or 1.0)
        kg_weight = float(getattr(self.cfg, "kg_weight", 0.3) or 0.3)

        for rank, item in enumerate(milvus_results):
            key = self._rrf_key(item)
            if not key:
                continue
            scores[key] = scores.get(key, 0.0) + dense_weight / (k + rank + 1)
            if key not in merged:
                merged[key] = _result_row(item, "milvus")
            else:
                self._fill_missing_metadata(merged[key], item)

        for rank, item in enumerate(es_results):
            key = self._rrf_key(item)
            if not key:
                continue
            scores[key] = scores.get(key, 0.0) + bm25_weight / (k + rank + 1)
            if key not in merged:
                merged[key] = _result_row(item, "es")
            else:
                merged[key]["source"] = self._merge_source(merged[key].get("source"), "es")
                self._fill_missing_metadata(merged[key], item)

        for rank, item in enumerate(kg_results or []):
            key = self._rrf_key(item)
            if not key:
                continue
            scores[key] = scores.get(key, 0.0) + kg_weight / (k + rank + 1)
            if key not in merged:
                merged[key] = _result_row(item, "kg")
            else:
                merged[key]["source"] = self._merge_source(merged[key].get("source"), "kg")
                self._fill_missing_metadata(merged[key], item)

        for key, item in merged.items():
            item["score"] = scores[key]

        sorted_items = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        return sorted_items[:top_k]

    def _rrf_key(self, item: dict) -> str:
        pg_id = item.get("pg_id")
        if pg_id is None:
            return ""
        return f"id:{pg_id}"

    def _fill_missing_metadata(self, target: dict, item: dict) -> None:
        for field in (
            "external_chunk_id",
            "doc_id",
            "title",
            "source_path",
            "source_url",
            "language",
            "domain",
            "chunk_idx",
            "parent_content",
            "parent_chunk_idx",
        ):
            if not target.get(field) and item.get(field) is not None:
                target[field] = item.get(field)

    def _merge_source(self, current: Optional[str], incoming: Optional[str]) -> str:
        if current == "hybrid" and incoming:
            return "hybrid"
        parts = []
        for value in (current or "", incoming or ""):
            for part in str(value).split("+"):
                if part and part not in parts and part != "hybrid":
                    parts.append(part)
        return "hybrid" if len(parts) > 1 else (parts[0] if parts else "unknown")

    def _rewrite_queries(self, question: str) -> List[str]:
        queries = [question]
        if not getattr(self.cfg, "rag_rewrite_enabled", False):
            return queries
        if not self._llm.cfg.is_real_llm():
            return queries
        target = max(1, int(getattr(self.cfg, "rag_rewrite_num_queries", 3) or 3))
        if target <= 1:
            return queries
        try:
            prompt = (
                "将用户技术检索问题改写成更适合 RAG 检索的等价查询。"
                f"输出 JSON：{{\"rewrites\":[...]}}，总数最多 {target - 1} 条。"
                "保留关键 API、配置项、错误码、类名和英文术语。只输出 JSON。\n\n"
                f"问题：{question}"
            )
            raw = self._llm.chat([Message(role="user", content=prompt)])
            rewrites = self._parse_rewrites(raw)
            for item in rewrites:
                if item and item not in queries:
                    queries.append(item)
                if len(queries) >= target:
                    break
        except Exception as e:
            logger.warning("⚠️  Query rewrite 失败，使用原始查询: %s", e)
        return queries

    def _parse_rewrites(self, raw: str) -> List[str]:
        raw = (raw or "").strip()
        if raw.startswith("```json"):
            raw = raw[len("```json") :].strip()
        elif raw.startswith("```"):
            raw = raw[len("```") :].strip()
        if raw.endswith("```"):
            raw = raw[:-3].strip()
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            values = parsed.get("rewrites") or parsed.get("queries") or []
        elif isinstance(parsed, list):
            values = parsed
        else:
            values = []
        return [str(item).strip() for item in values if str(item).strip()]

    def _get_reranker(self) -> Optional[LocalCrossEncoderReranker]:
        if not getattr(self.cfg, "rag_rerank_enabled", False):
            return None
        if getattr(self.cfg, "rag_reranker_provider", "none") != "local":
            return None
        if self._reranker is None:
            self._reranker = LocalCrossEncoderReranker(
                model_path=getattr(self.cfg, "rag_reranker_model_path", ""),
                device=getattr(self.cfg, "rag_reranker_device", "auto"),
                batch_size=getattr(self.cfg, "rag_reranker_batch_size", 4),
                max_length=getattr(self.cfg, "rag_reranker_max_length", 512),
            )
        return self._reranker

    def _rerank(self, question: str, rows: List[dict], top_k: int) -> List[dict]:
        reranker = self._get_reranker()
        if not reranker or not rows:
            return rows[:top_k]

        try:
            scoring_rows = self._format_rerank_inputs(rows)
            return rerank_results(
                question,
                rows,
                reranker,
                top_k=top_k,
                scoring_rows=scoring_rows,
            )
        except LocalRerankerError as e:
            logger.warning("⚠️  RAG reranker 不可用，保留 RRF 顺序: %s", e)
            return rows[:top_k]
        except Exception as e:
            logger.warning("⚠️  RAG rerank 失败，保留 RRF 顺序: %s", e)
            return rows[:top_k]

    def _format_rerank_inputs(self, rows: List[dict]) -> List[dict]:
        mode = getattr(self.cfg, "rag_reranker_input_mode", "metadata_context")
        if mode == "raw":
            return [
                {
                    **row,
                    "text": row.get("content", ""),
                    "rerank_input_mode": "raw",
                }
                for row in rows
            ]

        window = int(getattr(self.cfg, "rag_reranker_input_neighbor_window", 1) or 0)
        neighbors_by_pg_id: Dict[int, List[dict]] = {}
        if window > 0:
            neighbors = self.inf.load_rag_chunk_neighbors(
                rows,
                window=window,
                limit=max(len(rows) * (window * 2 + 1), len(rows)),
            )
            by_doc_chunk = {
                (neighbor.get("doc_id"), neighbor.get("chunk_idx")): neighbor
                for neighbor in neighbors
            }
            for row in rows:
                pg_id = row.get("pg_id")
                if pg_id is None:
                    continue
                items = []
                for offset in range(-window, window + 1):
                    chunk_idx = row.get("chunk_idx")
                    if chunk_idx is None:
                        continue
                    try:
                        key = (row.get("doc_id"), int(chunk_idx) + offset)
                    except (TypeError, ValueError):
                        continue
                    neighbor = by_doc_chunk.get(key)
                    if neighbor:
                        items.append(neighbor)
                neighbors_by_pg_id[int(pg_id)] = items

        formatted = []
        for row in rows:
            text = metadata_context_text(row, neighbors_by_pg_id)
            item = dict(row)
            item["text"] = text
            item["rerank_input_mode"] = "metadata_context"
            item["rerank_input_sha256"] = text_sha256(text)
            formatted.append(item)
        return formatted

    def _expand_doc_window(self, candidates: List[dict], top_k: int) -> List[dict]:
        window = int(getattr(self.cfg, "rag_neighbor_window", 1) or 0)
        if not candidates:
            return []

        expanded: List[dict] = []
        seen = set()

        def append(row: dict, source: str = "") -> None:
            pg_id = row.get("pg_id")
            key = f"id:{pg_id}" if pg_id is not None else f"c:{(row.get('content') or '')[:100]}"
            if key in seen:
                return
            seen.add(key)
            item = dict(row)
            if source:
                item.setdefault("candidate_source", source)
            expanded.append(item)

        for row in candidates:
            append(row, "retrieved")
            if len(expanded) >= top_k and window <= 0:
                break

        if window > 0:
            neighbors = self.inf.load_rag_chunk_neighbors(
                candidates,
                window=window,
                limit=max(top_k * 3, top_k),
            )
            base_scores = {row.get("pg_id"): float(row.get("score", 0.0)) for row in candidates}
            for neighbor in neighbors:
                source_score = base_scores.get(neighbor.get("pg_id"), 0.0)
                neighbor["score"] = max(float(neighbor.get("score", 0.0) or 0.0), source_score * 0.92)
                neighbor["source"] = neighbor.get("source") or "doc_window"
                append(neighbor, "doc_window")

        expanded.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        return expanded[:top_k]

    def _build_context(self, rows: List[dict]) -> str:
        max_chars = int(getattr(self.cfg, "rag_max_context_chars", 12000) or 12000)
        parts: List[str] = []
        used = 0
        seen_blocks = set()
        for row in rows:
            content = row.get("parent_content") or row.get("content") or ""
            if not content:
                continue
            block_key = row.get("parent_content") or row.get("external_chunk_id") or content[:120]
            if block_key in seen_blocks:
                continue
            seen_blocks.add(block_key)
            header_bits = []
            if row.get("title"):
                header_bits.append(f"Title: {row['title']}")
            if row.get("source_path"):
                header_bits.append(f"Source: {row['source_path']}")
            if row.get("external_chunk_id"):
                header_bits.append(f"Chunk: {row['external_chunk_id']}")
            block = "\n".join(header_bits + [content]) if header_bits else content
            if used and used + len(block) + 2 > max_chars:
                break
            parts.append(block)
            used += len(block) + 2
        return "\n\n".join(parts)
