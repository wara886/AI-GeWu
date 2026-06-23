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
