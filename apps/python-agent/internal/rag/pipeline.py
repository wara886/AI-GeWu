"""Explicit orchestration for the existing RAG retrieval stages."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class RetrievalPipeline:
    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def retrieve(
        self,
        question: str,
        cancellation_callback: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[dict], str]:
        engine = self.engine
        started_at = time.perf_counter()
        timings: Dict[str, int] = {}

        def mark(name: str, since: float) -> float:
            now = time.perf_counter()
            timings[name] = int((now - since) * 1000)
            return now

        def stop_if_cancelled(stage: str) -> bool:
            if not engine._is_cancelled(cancellation_callback):
                return False
            timings["total_ms"] = int((time.perf_counter() - started_at) * 1000)
            engine._record_cancellation(stage)
            return True

        if stop_if_cancelled("retrieve_before"):
            return [], ""

        if engine.inf.ready.postgresql != "connected":
            engine._last_diagnostics = {
                "status": "unavailable",
                "reason": "postgresql_disconnected",
                "fallback": "none",
            }
            return [], ""

        top_k = max(1, engine.cfg.top_k)
        context_top_k = max(top_k, int(getattr(engine.cfg, "rag_context_top_k", 8) or 8))
        if engine._is_upload_question(question):
            context_top_k = max(
                context_top_k,
                int(getattr(engine.cfg, "rag_upload_boost_max_chunks", 12) or 12),
            )
        fetch_multiplier = max(2, int(getattr(engine.cfg, "rag_fetch_multiplier", 5) or 5))
        base_candidate_top_k = max(context_top_k * fetch_multiplier, top_k * fetch_multiplier)
        rerank_candidate_top_k = 0
        if getattr(engine.cfg, "rag_rerank_enabled", False):
            rerank_candidate_top_k = max(
                context_top_k,
                int(getattr(engine.cfg, "rag_reranker_candidate_top_k", 20) or 20),
            )
            base_candidate_top_k = max(base_candidate_top_k, rerank_candidate_top_k)

        tick = time.perf_counter()
        route = engine._classify_meta_tags(question)
        tick = mark("meta_tag_ms", tick)
        candidate_top_k, candidate_pool = engine._candidate_pool_limit(
            question,
            route,
            base_candidate_top_k,
        )
        eval_candidate_top_k = int(getattr(engine.cfg, "rag_eval_candidate_top_k", 0) or 0)
        if eval_candidate_top_k > 0:
            candidate_top_k = max(context_top_k, eval_candidate_top_k)
            candidate_pool = dict(candidate_pool)
            candidate_pool["override"] = "rag_eval_candidate_top_k"
            candidate_pool["max_n"] = candidate_top_k
        tick = mark("candidate_pool_ms", tick)

        engine._last_diagnostics = {
            "status": "searching",
            "queries": [question],
            "meta_tags": route.to_dict() if route else {},
            "routes": {},
            "fallback": "",
            "warnings": [],
            "candidate_top_k": candidate_top_k,
            "candidate_pool": candidate_pool,
            "retrieval_contract": {
                "rrf_constant_k": int(getattr(engine.cfg, "rrf_constant_k", 60) or 60),
                "dense_weight": float(getattr(engine.cfg, "semantic_weight", 1.0) or 1.0),
                "bm25_weight": float(getattr(engine.cfg, "bm25_weight", 1.0) or 1.0),
                "fetch_multiplier": fetch_multiplier,
                "candidate_pool_top_k": candidate_top_k,
                "rerank_top_n": rerank_candidate_top_k,
                "context_top_k": context_top_k,
            },
            "timings_ms": timings,
            "document_scope": {
                "selected_document_ids": sorted(getattr(engine, "_active_document_ids", set()) or set()),
                "restricted": bool(getattr(engine, "_active_document_ids", set())),
            },
        }

        if stop_if_cancelled("rewrite_before"):
            return [], ""
        queries = engine._rewrite_queries(
            question,
            route=route,
            cancellation_callback=cancellation_callback,
        )
        tick = mark("rewrite_ms", tick)
        if stop_if_cancelled("rewrite_after"):
            return [], ""
        engine._last_diagnostics["queries"] = queries

        fused_candidates = engine._search_multi(
            queries,
            candidate_top_k,
            cancellation_callback=cancellation_callback,
        )
        fused_candidates = engine._filter_document_scope(fused_candidates)
        tick = mark("search_ms", tick)
        if stop_if_cancelled("search_after"):
            return [], ""
        if stop_if_cancelled("boost_before"):
            return [], ""

        fused_candidates = engine._apply_meta_tag_boost(route, fused_candidates)
        if stop_if_cancelled("boost_meta_tag_after"):
            return [], ""
        fused_candidates = engine._apply_direct_evidence_boost(question, fused_candidates)
        if stop_if_cancelled("boost_direct_evidence_after"):
            return [], ""
        fused_candidates = engine._apply_metadata_boost(question, fused_candidates)
        if stop_if_cancelled("boost_metadata_after"):
            return [], ""
        fused_candidates = engine._apply_upload_boost(question, fused_candidates, candidate_top_k)
        engine._record_candidate_signal_ablation(fused_candidates, context_top_k)
        tick = mark("boost_ms", tick)
        if stop_if_cancelled("boost_after"):
            return [], ""

        expanded_top_k = context_top_k
        if getattr(engine.cfg, "rag_rerank_enabled", False):
            expanded_top_k = max(
                context_top_k,
                int(getattr(engine.cfg, "rag_reranker_candidate_top_k", 20) or 20),
            )
        fused = engine._expand_doc_window(fused_candidates, expanded_top_k)
        fused = engine._filter_document_scope(fused)
        tick = mark("expand_window_ms", tick)
        if stop_if_cancelled("rerank_before"):
            return [], ""

        reranked = engine._rerank(
            question,
            fused,
            context_top_k,
            cancellation_callback=cancellation_callback,
        )
        tick = mark("rerank_ms", tick)
        if stop_if_cancelled("rerank_after"):
            return [], ""
        fused = engine._finalize_ranked_results(reranked, context_top_k)
        fused = engine._filter_document_scope(fused)
        tick = mark("final_rank_ms", tick)
        engine._finalize_search_diagnostics(fused)
        if not fused:
            timings["total_ms"] = int((time.perf_counter() - started_at) * 1000)
            return [], ""

        context = engine._build_context(fused)
        mark("build_context_ms", tick)
        timings["total_ms"] = int((time.perf_counter() - started_at) * 1000)
        if not context:
            return [], ""
        return fused, context
