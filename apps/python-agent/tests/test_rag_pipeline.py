from types import SimpleNamespace

from internal.rag.pipeline import RetrievalPipeline


class FakeEngine:
    def __init__(self, *, postgresql="connected"):
        self.inf = SimpleNamespace(ready=SimpleNamespace(postgresql=postgresql))
        self.cfg = SimpleNamespace(
            top_k=2,
            rag_context_top_k=3,
            rag_upload_boost_max_chunks=12,
            rag_fetch_multiplier=2,
            rag_rerank_enabled=True,
            rag_reranker_candidate_top_k=4,
            rag_eval_candidate_top_k=0,
            rrf_constant_k=60,
            semantic_weight=1.0,
            bm25_weight=1.0,
        )
        self.calls = []
        self._last_diagnostics = {}
        self._active_document_ids = set()
        self.cancelled_at = ""

    def _is_cancelled(self, callback):
        return bool(callback and callback())

    def _record_cancellation(self, stage):
        self.cancelled_at = stage
        self._last_diagnostics = {"status": "cancelled", "cancelled_at": stage}

    def _is_upload_question(self, _question):
        return False

    def _classify_meta_tags(self, _question):
        self.calls.append("plan")
        return None

    def _candidate_pool_limit(self, _question, _route, top_k):
        self.calls.append("candidate_pool")
        return top_k, {"max_n": top_k}

    def _rewrite_queries(self, question, **_kwargs):
        self.calls.append("rewrite")
        return [question, f"{question} expanded"]

    def _search_multi(self, _queries, _top_k, **_kwargs):
        self.calls.append("retrieve_fuse")
        return [{"id": "row-1", "content": "evidence"}]

    def _filter_document_scope(self, rows):
        return list(rows)

    def _apply_meta_tag_boost(self, _route, rows):
        self.calls.append("meta_boost")
        return rows

    def _apply_direct_evidence_boost(self, _question, rows):
        self.calls.append("evidence_boost")
        return rows

    def _apply_metadata_boost(self, _question, rows):
        self.calls.append("metadata_boost")
        return rows

    def _apply_upload_boost(self, _question, rows, _top_k):
        self.calls.append("upload_boost")
        return rows

    def _record_candidate_signal_ablation(self, _rows, _top_k):
        self.calls.append("signal_diagnostics")

    def _expand_doc_window(self, rows, _top_k):
        self.calls.append("expand_window")
        return rows

    def _rerank(self, _question, rows, _top_k, **_kwargs):
        self.calls.append("rerank")
        return rows

    def _finalize_ranked_results(self, rows, _top_k):
        self.calls.append("final_rank")
        return rows

    def _finalize_search_diagnostics(self, rows):
        self.calls.append("finalize_diagnostics")
        self._last_diagnostics["status"] = "ok" if rows else "empty"

    def _build_context(self, _rows):
        self.calls.append("build_context")
        return "context"


def test_pipeline_runs_explicit_retrieval_stages_in_order():
    engine = FakeEngine()

    rows, context = RetrievalPipeline(engine).retrieve("query")

    assert rows == [{"id": "row-1", "content": "evidence"}]
    assert context == "context"
    assert engine.calls == [
        "plan",
        "candidate_pool",
        "rewrite",
        "retrieve_fuse",
        "meta_boost",
        "evidence_boost",
        "metadata_boost",
        "upload_boost",
        "signal_diagnostics",
        "expand_window",
        "rerank",
        "final_rank",
        "finalize_diagnostics",
        "build_context",
    ]
    assert engine._last_diagnostics["retrieval_contract"] == {
        "rrf_constant_k": 60,
        "dense_weight": 1.0,
        "bm25_weight": 1.0,
        "fetch_multiplier": 2,
        "candidate_pool_top_k": 6,
        "rerank_top_n": 4,
        "context_top_k": 3,
    }


def test_pipeline_stops_before_side_effects_when_cancelled():
    engine = FakeEngine()

    result = RetrievalPipeline(engine).retrieve("query", cancellation_callback=lambda: True)

    assert result == ([], "")
    assert engine.calls == []
    assert engine.cancelled_at == "retrieve_before"


def test_pipeline_reports_disconnected_postgres_without_searching():
    engine = FakeEngine(postgresql="disconnected")

    result = RetrievalPipeline(engine).retrieve("query")

    assert result == ([], "")
    assert engine.calls == []
    assert engine._last_diagnostics == {
        "status": "unavailable",
        "reason": "postgresql_disconnected",
        "fallback": "none",
    }
