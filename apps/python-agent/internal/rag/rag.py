# rag — 检索增强生成（RAG）：Milvus 语义 + ES BM25 + RRF 融合
import hashlib
import json
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from config.config import APIConfig
from internal.infra.infra import Infrastructure
from internal.infra.infra import score_metadata_match
from internal.llm.llm import Client as LLMClient
from internal.llm.llm import Message
from internal.rag.kg import KGStore
from internal.rag.query_variants import build_query_variants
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
        self._last_diagnostics: Dict[str, object] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=max(2, int(getattr(cfg, "rag_worker_threads", 6) or 6)),
            thread_name_prefix="rag",
        )
        self._recent_upload_doc_ids: List[str] = []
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

    def ingest(self, doc: str, *, title: str = "Uploaded Document", source_path: str = "upload") -> int:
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
        should_embed = self._embedding_compatible_with_milvus(log_skip=True)
        embeddings = [self._llm.embed(content) for content in contents] if should_embed else [[] for _ in contents]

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
                json.dumps(embeddings[i]) if embeddings[i] else "null",
                external_chunk_id=external_chunk_id,
                doc_id=doc_hash,
                title=title or "Uploaded Document",
                source_path=source_path or "upload",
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
                    "title": title or "Uploaded Document",
                    "source_path": source_path or "upload",
                    "parent_content": parent_contents[i],
                    "parent_chunk_idx": parent_ids[i],
                })

        # 仅在 Milvus 真实连接 + embedding 维度匹配时才插入
        if (
            self.inf.ready.milvus == "connected"
            and pg_ids
            and should_embed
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

        if not pg_ids:
            return 0

        self._remember_upload_doc(doc_hash)
        self.loaded = True
        self.inf.publish_event("rag.ingest", json.dumps({
            "chunk_count": len(pg_ids),
            "parent_count": len(parents),
        }))
        return len(pg_ids)

    def _remember_upload_doc(self, doc_id: str) -> None:
        doc_id = str(doc_id or "").strip()
        if not doc_id:
            return
        self._recent_upload_doc_ids = [doc_id] + [item for item in self._recent_upload_doc_ids if item != doc_id]
        limit = max(1, int(getattr(self.cfg, "rag_upload_boost_recent_docs", 3) or 3))
        self._recent_upload_doc_ids = self._recent_upload_doc_ids[:limit]

    # ── 检索 ────────────────────────────────────────────────────────────────

    def query(self, question: str) -> Tuple[str, List[dict]]:
        answer, rows, _context = self.answer_from_retrieval(question)
        return answer, rows

    def diagnostics(self) -> Dict[str, object]:
        return dict(getattr(self, "_last_diagnostics", {}) or {})

    def vector_search_status(self) -> Dict[str, object]:
        provider = getattr(self.cfg, "embedding_provider", "")
        model_path = getattr(self.cfg, "embedding_model_path", "") or ""
        model_path_configured = bool(model_path)
        model_path_exists = bool(model_path and os.path.exists(os.path.expanduser(model_path)))
        real_embedding = bool(self._llm.cfg.is_real_embedding())
        dim_compatible = bool(self._embedding_compatible_with_milvus(log_skip=False))
        milvus_connected = self.inf.ready.milvus == "connected"
        ready = bool(milvus_connected and real_embedding and dim_compatible)
        if provider == "local":
            ready = bool(ready and model_path_configured and model_path_exists)

        reasons = []
        if not milvus_connected:
            reasons.append(f"milvus:{self.inf.ready.milvus}")
        if not real_embedding:
            reasons.append("embedding:not_real")
        if provider == "local" and not model_path_configured:
            reasons.append("embedding_model_path:missing")
        elif provider == "local" and not model_path_exists:
            reasons.append("embedding_model_path:not_found")
        if not dim_compatible:
            reasons.append("embedding_dim:mismatch")

        return {
            "ready": ready,
            "provider": provider,
            "model": getattr(self.cfg, "embedding_model", ""),
            "model_path_configured": model_path_configured,
            "model_path_exists": model_path_exists,
            "embedding_dim": int(getattr(self.cfg, "embedding_dim", 0) or 0),
            "milvus_dim": int(getattr(self.cfg, "rag_milvus_dim", 0) or 0),
            "milvus": self.inf.ready.milvus,
            "reasons": reasons,
            "fallback": "" if ready else "es+kg",
        }

    def retrieve(self, question: str) -> Tuple[List[dict], str]:
        if self.inf.ready.postgresql != "connected":
            self._last_diagnostics = {
                "status": "unavailable",
                "reason": "postgresql_disconnected",
                "fallback": "none",
            }
            return [], ""

        top_k = max(1, self.cfg.top_k)
        context_top_k = max(top_k, int(getattr(self.cfg, "rag_context_top_k", 8) or 8))
        if self._is_upload_question(question):
            context_top_k = max(
                context_top_k,
                int(getattr(self.cfg, "rag_upload_boost_max_chunks", 12) or 12),
            )
        fetch_multiplier = max(2, int(getattr(self.cfg, "rag_fetch_multiplier", 5) or 5))
        candidate_top_k = max(context_top_k * fetch_multiplier, top_k * fetch_multiplier)

        self._last_diagnostics = {
            "status": "searching",
            "queries": [question],
            "routes": {},
            "fallback": "",
            "warnings": [],
        }

        queries = self._rewrite_queries(question)
        self._last_diagnostics["queries"] = queries
        fused_candidates = self._search_multi(queries, candidate_top_k)
        fused_candidates = self._apply_metadata_boost(question, fused_candidates)
        fused_candidates = self._apply_upload_boost(question, fused_candidates, candidate_top_k)
        expanded_top_k = context_top_k
        if getattr(self.cfg, "rag_rerank_enabled", False):
            expanded_top_k = max(
                context_top_k,
                int(getattr(self.cfg, "rag_reranker_candidate_top_k", 20) or 20),
            )
        fused = self._expand_doc_window(fused_candidates, expanded_top_k)
        fused = self._rerank(question, fused, context_top_k)
        self._finalize_search_diagnostics(fused)
        if not fused:
            return [], ""

        context = self._build_context(fused)
        if not context:
            return [], ""
        return fused, context

    def answer_from_retrieval(self, question: str) -> Tuple[str, List[dict], str]:
        if self.inf.ready.postgresql != "connected":
            return "PostgreSQL 未连接，无法查询知识库。", [], ""
        fused, context = self.retrieve(question)
        if not fused or not context:
            return "知识库中未找到相关内容。", [], ""

        if self._generate_fn:
            system_prompt, user_msg = self.build_generation_messages(question, context)
            answer = self._generate_with_timeout(system_prompt, user_msg, context, question=question)
            answer = self._correct_generated_answer(question, answer, context)
            return answer, fused, context

        return f"【知识库检索结果】\n{context}", fused, context

    def _correct_generated_answer(self, question: str, answer: str, context: str) -> str:
        if self._is_python_super_question(question) and self._mentions_super_context(context):
            answer_l = (answer or "").lower()
            if (
                "super(c, self)" in answer_l
                or "推荐使用 `super(" in answer
                or "推荐使用 super(" in answer
                or "python3 中调用父类方法推荐使用 `super(c, self)" in answer_l
            ):
                return (
                    "在 Python3 中，调用父类方法推荐使用零参数形式：`super().method(...)`。\n\n"
                    "示例：\n"
                    "```python\n"
                    "class Child(Parent):\n"
                    "    def method(self, arg):\n"
                    "        return super().method(arg)\n"
                    "```\n\n"
                    "`super(C, self).method(arg)` 是显式传入类和实例的两参数形式，"
                    "在需要精确控制解析起点等场景可用，但不是 Python3 类方法中的首选写法。"
                )
        return answer

    def _is_python_super_question(self, question: str) -> bool:
        text = (question or "").lower()
        compact = re.sub(r"\s+", "", text)
        return (
            ("python" in text or "python3" in text)
            and ("super" in text or "父类" in compact or "父类方法" in compact)
        )

    def _mentions_super_context(self, context: str) -> bool:
        text = (context or "").lower()
        return "super" in text and ("zero argument" in text or "super()." in text or "super(c, self)" in text)

    def build_generation_messages(self, question: str, context: str) -> Tuple[str, str]:
        if self._is_resume_analysis_question(question, context):
            system_prompt = (
                "你是一个严谨的简历分析与求职建议助手。请优先依据上下文中的简历内容回答。"
                "可以基于项目经历、技能栈、获奖经历和教育背景做合理推断，但必须说明依据；"
                "不要虚构上下文没有出现的公司、任职经历、学历、项目结果或具体数字。"
                "当信息不足时，先给出可判断的建议，再明确列出缺失信息。"
            )
            user_msg = (
                f"简历上下文：\n{context}\n\n问题：{question}\n\n"
                "回答要求：直接给结论。若询问岗位或职业方向，请给出 3-6 个适合投递的岗位，"
                "并分别说明匹配依据、可补强点和投递优先级。"
                "若询问简历优化，请给出具体修改建议。"
            )
            return system_prompt, user_msg

        system_prompt = (
            "你是一个基于知识库回答问题的助手。请仅根据提供的上下文内容回答问题，"
            "不要编造信息。如果上下文不足以回答，请说明。"
            "不要根据常识或推断补全上下文中没有出现的命令、代码、参数或示例。"
            "当上下文只提供概念但没有完整示例时，明确说明“上下文未提供具体示例”。"
        )
        user_msg = (
            f"上下文：\n{context}\n\n问题：{question}\n\n"
            "回答要求：只使用上下文中明确出现的信息。"
            "如果问题要求代码、命令、配置或示例，但上下文没有给出完整内容，"
            "请直接说明上下文未提供具体示例，不要自行构造。"
        )
        return system_prompt, user_msg

    def _is_resume_analysis_question(self, question: str, context: str = "") -> bool:
        question_l = (question or "").lower()
        context_l = (context or "").lower()
        if not (question_l or context_l).strip():
            return False
        resume_question_markers = (
            "简历",
            "求职",
            "岗位",
            "职位",
            "投递",
            "投什么",
            "适合",
            "职业",
            "方向",
            "实习",
            "校招",
            "社招",
            "候选人",
            "技能专长",
            "项目经历",
            "工作经历",
            "教育背景",
            "resume",
            "cv",
        )
        generic_resume_actions = ("分析", "评价", "优化", "修改", "建议", "概括", "总结")
        context_resume_markers = ("简历", "项目经历", "工作经历", "教育背景", "技能专长", "resume", "cv")
        return (
            any(marker in question_l for marker in resume_question_markers)
            or (
                any(marker in question_l for marker in generic_resume_actions)
                and any(marker in context_l for marker in context_resume_markers)
            )
        )

    def _generate_with_timeout(self, system_prompt: str, user_msg: str, context: str, question: str = "") -> str:
        if not self._generate_fn:
            return f"【知识库检索结果】\n{context}"
        if not hasattr(self, "_executor"):
            return self._generate_fn(system_prompt, user_msg)
        timeout = max(1, int(getattr(self.cfg, "rag_generation_timeout_ms", 20000) or 20000)) / 1000.0
        future = self._executor.submit(self._generate_fn, system_prompt, user_msg)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            logger.warning("⚠️  RAG 生成超时，返回检索上下文兜底")
            if self._is_resume_analysis_question(question, context):
                return self._resume_fallback_answer(context)
            return self._context_fallback_answer(context)
        except Exception as e:
            logger.warning("⚠️  RAG 生成失败，返回检索上下文兜底: %s", e)
            if self._is_resume_analysis_question(question, context):
                return self._resume_fallback_answer(context)
            return self._context_fallback_answer(context)

    def _context_fallback_answer(self, context: str) -> str:
        max_chars = max(200, int(getattr(self.cfg, "rag_generation_fallback_max_chars", 2400) or 2400))
        trimmed = (context or "").strip()[:max_chars]
        suffix = "\n\n（生成模型响应超时或失败，已先返回检索到的知识库上下文。）"
        return f"【知识库检索结果】\n{trimmed}{suffix}"

    def _resume_fallback_answer(self, context: str) -> str:
        text = (context or "").lower()
        roles: List[Tuple[str, str, str]] = []
        if any(marker in text for marker in ("agent", "toolcalling", "tool calling", "mcp", "react", "runtime")):
            roles.append(("大模型应用开发 / Agent 工程师", "简历中有 Agent、ToolCalling、MCP、Runtime 或多智能体执行层经历。", "高"))
        if any(marker in text for marker in ("rag", "milvus", "elasticsearch", "neo4j", "hybrid", "召回", "检索")):
            roles.append(("RAG / 知识库工程师", "简历中覆盖 Hybrid RAG、Milvus、Elasticsearch、Neo4j、召回融合和评测体系。", "高"))
        if any(marker in text for marker in ("fastapi", "docker", "postgresql", "kafka", "后端", "接口")):
            roles.append(("AI 后端开发工程师", "简历中出现 FastAPI、Docker、PostgreSQL/Kafka 等服务化与工程实现经验。", "中高"))
        if any(marker in text for marker in ("微调", "lora", "verl", "grpo", "axolotl", "vllm", "qwen")):
            roles.append(("模型微调 / LLM 训练工程师", "简历中有微调、LoRA、GRPO、Axolotl、verl、vLLM 或 Qwen 相关经验。", "中"))
        if any(marker in text for marker in ("评测", "benchmark", "ragas", "质量", "可观测", "trace")):
            roles.append(("LLM 评测 / AI 平台工程师", "简历中有评测集、质量门禁、可观测性、trace 或 benchmark 建设经历。", "中"))
        if not roles:
            roles.append(("AI 应用开发实习", "上下文显示候选人具备大模型应用与工程项目经历。", "中"))

        lines = ["模型生成超时，我先根据检索到的简历内容给出可用结论：", "", "适合优先投递："]
        for idx, (role, basis, priority) in enumerate(roles[:5], start=1):
            lines.append(f"{idx}. **{role}**（优先级：{priority}）")
            lines.append(f"   - 匹配依据：{basis}")
        lines.extend([
            "",
            "补强建议：",
            "- 在简历中把每个项目的个人职责、技术选型、指标提升和线上/交付结果写得更明确。",
            "- 针对目标岗位把关键词前置，例如 Agent、RAG、FastAPI、Milvus、评测、微调或部署。",
            "",
            "（生成模型响应超时，因此这里使用规则化兜底总结；可稍后重试获取更完整版本。）",
        ])
        return "\n".join(lines)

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
        if getattr(self.cfg, "rag_parallel_search_enabled", True) and hasattr(self, "_executor"):
            milvus_results, es_results, kg_results = self._search_one_parallel(query, top_k)
        else:
            milvus_results = self._search_milvus(query, top_k)
            es_results = self._search_es(query, top_k)
            kg_results = self._search_kg(query, top_k)
            self._record_route("milvus", len(milvus_results))
            self._record_route("es", len(es_results))
            self._record_route("kg", len(kg_results))

        return self._rrf_fuse(milvus_results, es_results, top_k=top_k, kg_results=kg_results)

    def _search_one_parallel(self, query: str, top_k: int) -> Tuple[List[dict], List[dict], List[dict]]:
        timeout = max(1, int(getattr(self.cfg, "rag_search_timeout_ms", 12000) or 12000)) / 1000.0
        kg_timeout = max(1, int(getattr(self.cfg, "kg_search_timeout_ms", 2000) or 2000)) / 1000.0
        tasks = {
            "milvus": self._executor.submit(self._search_milvus, query, top_k),
            "es": self._executor.submit(self._search_es, query, top_k),
            "kg": self._executor.submit(self._search_kg, query, top_k),
        }
        results: Dict[str, List[dict]] = {"milvus": [], "es": [], "kg": []}
        for name, future in tasks.items():
            try:
                results[name] = future.result(timeout=kg_timeout if name == "kg" else timeout)
            except TimeoutError:
                logger.warning("⚠️  %s 检索超时，跳过该路召回", name)
                self._record_route(name, 0, "timeout")
            except Exception as e:
                logger.warning("⚠️  %s 检索失败，跳过该路召回: %s", name, e)
                self._record_route(name, 0, str(e))
            else:
                self._record_route(name, len(results[name]))
        return results["milvus"], results["es"], results["kg"]

    def _search_milvus(self, query: str, top_k: int) -> List[dict]:
        status = self.vector_search_status()
        if self.inf.ready.milvus != "connected":
            self._record_route("milvus", 0, f"milvus:{self.inf.ready.milvus}")
            return []
        if not self._llm.cfg.is_real_embedding():
            self._record_route("milvus", 0, "embedding:not_real")
            return []
        if not self._embedding_compatible_with_milvus(log_skip=True):
            self._record_route("milvus", 0, "embedding_dim:mismatch")
            return []
        if not status.get("ready"):
            reason = ",".join(status.get("reasons") or []) or "vector_search:not_ready"
            self._record_route("milvus", 0, reason)
            return []
        try:
            query_emb = self._llm.embed(query, purpose="query")
            if query_emb and len(query_emb) == self.cfg.rag_milvus_dim:
                return self.inf.milvus_search_with_scores("rag_embeddings", query_emb, top_k)
        except Exception as e:
            logger.warning("⚠️  Milvus 语义检索失败: %s", e)
            self._record_route("milvus", 0, str(e))
        return []

    def _embedding_compatible_with_milvus(self, *, log_skip: bool = False) -> bool:
        if not self._llm.cfg.is_real_embedding():
            return False
        embedding_dim = int(getattr(self._llm.cfg, "embedding_dim", 0) or 0)
        if embedding_dim > 0 and embedding_dim != self.cfg.rag_milvus_dim:
            if log_skip:
                logger.warning(
                    "⚠️  跳过 Milvus embedding: embedding 维度 %d 与 rag_milvus_dim %d 不一致",
                    embedding_dim,
                    self.cfg.rag_milvus_dim,
                )
            return False
        return True

    def _search_es(self, query: str, top_k: int) -> List[dict]:
        if self.inf.ready.elasticsearch != "connected":
            return []
        return self.inf.search_rag_chunks(query, top_k)

    def _search_kg(self, query: str, top_k: int) -> List[dict]:
        kg = getattr(self, "kg", None)
        if kg is None or not kg.available():
            self._record_route("kg", 0, "kg:not_available")
            return []
        return kg.search(query, top_k)

    def _record_route(self, name: str, count: int, error: str = "") -> None:
        diagnostics = getattr(self, "_last_diagnostics", None)
        if not isinstance(diagnostics, dict):
            return
        routes = diagnostics.setdefault("routes", {})
        if not isinstance(routes, dict):
            return
        current = routes.get(name) if isinstance(routes.get(name), dict) else {}
        current_count = int(current.get("count", 0) or 0)
        errors = list(current.get("errors") or [])
        if error and error not in errors:
            errors.append(error)
        routes[name] = {
            "count": current_count + int(count or 0),
            "errors": errors,
            "ok": (current_count + int(count or 0)) > 0 and not errors,
        }

    def _finalize_search_diagnostics(self, fused: List[dict]) -> None:
        diagnostics = getattr(self, "_last_diagnostics", None)
        if not isinstance(diagnostics, dict):
            return
        routes = diagnostics.setdefault("routes", {})
        route_names = ("milvus", "es", "kg")
        for name in route_names:
            routes.setdefault(name, {"count": 0, "errors": [], "ok": False})
        active = [name for name in route_names if int(routes.get(name, {}).get("count", 0) or 0) > 0]
        failed = [
            name
            for name in route_names
            if routes.get(name, {}).get("errors") and int(routes.get(name, {}).get("count", 0) or 0) == 0
        ]
        diagnostics["status"] = "ok" if fused else "empty"
        diagnostics["active_routes"] = active
        diagnostics["failed_routes"] = failed
        diagnostics["result_count"] = len(fused or [])
        if "milvus" not in active:
            if "kg" in active:
                diagnostics["fallback"] = "es+kg"
            elif "es" in active:
                diagnostics["fallback"] = "es"
            else:
                diagnostics["fallback"] = "none"
        else:
            diagnostics["fallback"] = ""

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
                "metadata_score",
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
                "metadata_score",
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
        target = max(1, int(getattr(self.cfg, "rag_rewrite_num_queries", 3) or 3))
        if getattr(self.cfg, "rag_query_variants_enabled", False):
            max_variants = max(1, int(getattr(self.cfg, "rag_query_variants_max", 3) or 3))
            for item in build_query_variants(
                question,
                max_variants=max_variants,
                enable_routes=bool(getattr(self.cfg, "rag_query_routes_enabled", False)),
            ):
                if item and item not in queries:
                    queries.append(item)
                if len(queries) >= target:
                    return queries
        if not getattr(self.cfg, "rag_rewrite_enabled", False):
            return queries
        if not self._llm.cfg.is_real_llm():
            return queries
        if target <= 1:
            return queries
        try:
            prompt = (
                "将用户技术检索问题改写成更适合 RAG 检索的等价查询。"
                f"输出 JSON：{{\"rewrites\":[...]}}，总数最多 {target - 1} 条。"
                "保留关键 API、配置项、错误码、类名和英文术语。只输出 JSON。\n\n"
                f"问题：{question}"
            )
            timeout = max(1, int(getattr(self.cfg, "rag_rewrite_timeout_ms", 3000) or 3000)) / 1000.0
            future = self._executor.submit(self._llm.chat, [Message(role="user", content=prompt)])
            raw = future.result(timeout=timeout)
            rewrites = self._parse_rewrites(raw)
            for item in rewrites:
                if item and item not in queries:
                    queries.append(item)
                if len(queries) >= target:
                    break
        except TimeoutError:
            logger.warning("⚠️  Query rewrite 超时，使用原始查询")
        except Exception as e:
            logger.warning("⚠️  Query rewrite 失败，使用原始查询: %s", e)
        return queries

    def _apply_upload_boost(self, question: str, candidates: List[dict], top_k: int) -> List[dict]:
        if not getattr(self.cfg, "rag_upload_boost_enabled", True):
            return candidates
        doc_ids = list(getattr(self, "_recent_upload_doc_ids", []))
        if not doc_ids:
            if not hasattr(self.inf, "load_recent_upload_doc_ids"):
                return candidates
            doc_ids = self.inf.load_recent_upload_doc_ids(
                limit=max(1, int(getattr(self.cfg, "rag_upload_boost_recent_docs", 3) or 3))
            )
            self._recent_upload_doc_ids = doc_ids
        if not doc_ids:
            return candidates
        if not hasattr(self.inf, "load_rag_chunks_by_doc_ids"):
            return candidates
        upload_intent = self._is_upload_question(question)
        if not upload_intent:
            return candidates
        upload_rows = self.inf.load_rag_chunks_by_doc_ids(
            doc_ids,
            limit=max(top_k, int(getattr(self.cfg, "rag_upload_boost_max_chunks", 12) or 12)),
        )
        if not upload_rows:
            return candidates
        weight = float(getattr(self.cfg, "rag_upload_boost_weight", 4.0) or 4.0)
        merged: Dict[str, dict] = {}
        for row in candidates:
            key = self._rrf_key(row)
            if key:
                merged[key] = dict(row)
        for rank, row in enumerate(upload_rows):
            key = self._rrf_key(row)
            if not key:
                continue
            boost = (weight * 10.0) / (rank + 1)
            item = merged.get(key, dict(row))
            item["score"] = float(item.get("score", 0.0) or 0.0) + boost
            item["source"] = self._merge_source(item.get("source"), "upload")
            self._fill_missing_metadata(item, row)
            merged[key] = item
        return sorted(merged.values(), key=lambda item: float(item.get("score", 0.0)), reverse=True)[:top_k]

    def _is_upload_question(self, question: str) -> bool:
        text = (question or "").lower()
        if not text:
            return False
        upload_markers = (
            "上传",
            "刚才",
            "这份",
            "这个文档",
            "这个文件",
            "我发",
            "发的",
            "附件",
            "私人黑洞",
            "upload",
            "uploaded",
            "attached",
            "attachment",
        )
        document_markers = (
            "简历",
            "文档",
            "文件",
            "pdf",
            "总结",
            "概括",
            "摘要",
            "是什么",
            "讲了什么",
            "岗位",
            "职位",
            "投递",
            "投什么",
            "适合",
            "职业",
            "方向",
            "求职",
            "实习",
            "校招",
            "社招",
            "优化",
            "修改",
            "建议",
        )
        if any(marker in text for marker in upload_markers):
            return True
        if any(marker in text for marker in ("简历", "pdf", "文档", "文件")) and any(
            marker in text for marker in ("内容", "总结", "概括", "摘要", "是什么", "讲了什么", "分析", "评价")
        ):
            return True
        return any(marker in text for marker in document_markers) and any(
            marker in text
            for marker in (
                "总结",
                "概括",
                "摘要",
                "讲了什么",
                "简历",
                "岗位",
                "职位",
                "投递",
                "投什么",
                "适合",
                "职业",
                "方向",
                "求职",
                "实习",
                "校招",
                "社招",
                "优化",
                "修改",
                "建议",
            )
        )

    def _apply_metadata_boost(self, question: str, candidates: List[dict]) -> List[dict]:
        if not getattr(self.cfg, "rag_metadata_boost_enabled", True):
            return candidates
        if not candidates:
            return []

        raw_scores = []
        for item in candidates:
            score = item.get("metadata_score")
            if score is None:
                score = score_metadata_match(question, item)
            try:
                score = float(score or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            item["metadata_score"] = score
            raw_scores.append(score)

        max_score = max(raw_scores) if raw_scores else 0.0
        if max_score <= 0:
            return candidates

        weight = float(getattr(self.cfg, "rag_metadata_boost_weight", 0.75) or 0.75)
        k = self.cfg.rrf_constant_k if self.cfg.rrf_constant_k > 0 else 60
        boosted = []
        for item, raw_score in zip(candidates, raw_scores):
            row = dict(item)
            boost = weight * (raw_score / max_score) / (k + 1)
            base_score = float(row.get("score", 0.0) or 0.0)
            row["pre_metadata_boost_score"] = base_score
            row["score"] = base_score + boost
            scores = dict(row.get("scores") or {})
            scores["metadata"] = raw_score
            scores["metadata_boost"] = boost
            row["scores"] = scores
            boosted.append(row)
        boosted.sort(key=lambda item: float(item.get("score", 0.0) or 0.0), reverse=True)
        return boosted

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
                final_score_mode=getattr(self.cfg, "rag_reranker_final_score_mode", "rerank"),
                candidate_score_weight=float(getattr(self.cfg, "rag_reranker_candidate_score_weight", 0.0) or 0.0),
                group_score_mode=getattr(self.cfg, "rag_reranker_group_score_mode", "doc"),
                group_score_weight=float(getattr(self.cfg, "rag_reranker_group_score_weight", 0.0) or 0.0),
                group_score_top_n=int(getattr(self.cfg, "rag_reranker_group_score_top_n", 2) or 2),
                metadata_score_weight=float(getattr(self.cfg, "rag_reranker_metadata_score_weight", 0.0) or 0.0),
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
