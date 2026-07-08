# Development Log

This public log summarizes the clean repository history and major engineering milestones.

## 2026-06-22

- Rebuilt AGI-saber as a clean public repository without upstream AGI-Core git history.
- Added Python Agent runtime under `apps/python-agent`.
- Added reproducible RAG benchmark under `benchmarks/rag-benchmark`.
- Excluded local secrets, virtual environments, source caches, FAISS/BM25 binary indexes, and private resume artifacts.
- Documented current formal v1 benchmark metrics:
  - BGE-M3 Dense NDCG@10=0.4045.
  - BM25(mixed) NDCG@10=0.1936.
  - Equal Hybrid RRF NDCG@10=0.3407.
  - Weighted Hybrid RRF best NDCG@10=0.4019.
  - RAGAS faithfulness=0.6651, context_precision=0.5700, context_recall=0.4833.

## 2026-06-23

- Re-scoped the GitHub-facing repository to Python Agent + RAG benchmark only.
- Replaced the root README with a Python-first project overview, architecture flow, run commands, and real benchmark truth.
- Documented the source-of-truth rule: `AGI-saber-agent-platform` is the GitHub publishing line, `AGI-saber-python` is the local Python debugging workspace, and `AGI-saber-python-upstream` is only for external upstream comparison.
- Generated and evaluated Golden Queries v2:
  - 150 queries over the same 1,500 real documents and 18,307 chunks.
  - 49 Codex-assisted review rows imported for release gating.
  - Average relevant chunks per query increased from 1.00 to 7.95.
  - BGE-M3 Dense NDCG@10=0.4295.
  - Weighted Hybrid RRF best NDCG@10=0.4338 with dense_weight=1.0, bm25_weight=0.3, rrf_k=20, fetch_multiplier=5.
  - RAGAS faithfulness=0.6439, context_precision=0.5172, context_recall=0.3684.

## 2026-07-08

- Continued Python runtime alignment with the Go reference implementation.
- Completed and pushed P2-P5:
  - Required prompt context constraints.
  - Runtime stream events.
  - Frontend document library panel.
  - Frontend rendering for Go-compatible SSE events.
- Added the current alignment tracker: `docs/go_alignment_status.md`.
- Updated benchmark documentation to the current v2.5 retrieval-only truth:
  - Weighted Hybrid + doc-window + BGE reranker + candidate-score fusion.
  - Strict aggregate NDCG@10=0.6420, Recall@10=0.5678, Hit@10=0.9400.
  - Clarified that older 0.76-level values are document-hit/candidate-recall diagnostics,
    not aggregate NDCG@10.
- Productized the v2.5 RAG rerank fusion strategy in the Python agent:
  - Added `rerank_candidate_z` final scoring with candidate-score weight 0.4.
  - Kept the behavior gated behind local reranker configuration.
  - Verified with targeted rerank tests and the full Python agent P0 suite.
- Added a repeatable end-to-end client smoke path:
  - `apps/python-agent/scripts/client_smoke.py` covers frontend load, status, tools,
    SSE chat, document list, sandbox status, and cancel.
  - The smoke path uses sandbox `exec_command` tool mode to avoid LLM token spend.
