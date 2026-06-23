# Development Log

This public log summarizes the clean repository history and major engineering milestones.

## 2026-06-22

- Rebuilt AGI-saber as a clean public monorepo without upstream AGI-Core git history.
- Added Python Agent runtime under `apps/python-agent`.
- Added Go service implementation under `apps/go-service`.
- Added reproducible RAG benchmark under `benchmarks/rag-benchmark`.
- Excluded local secrets, virtual environments, source caches, FAISS/BM25 binary indexes, and private resume artifacts.
- Documented current formal v1 benchmark metrics:
  - BGE-M3 Dense NDCG@10=0.4045.
  - BM25(mixed) NDCG@10=0.1936.
  - Equal Hybrid RRF NDCG@10=0.3407.
  - Weighted Hybrid RRF best NDCG@10=0.4019.
  - RAGAS faithfulness=0.6651, context_precision=0.5700, context_recall=0.4833.

## 2026-06-23

- Replaced the root README with the Go service overview requested for the GitHub landing page.
- Added top-level monorepo navigation to make `apps/go-service`, `apps/python-agent`, `benchmarks/rag-benchmark`, and `docs` visible from the first screen.
- Documented the development source-of-truth rule: `AGI-saber-agent-platform` is the GitHub publishing line, while `AGI-saber-python`, `AGI-saber-go`, and `AGI-saber-python-upstream` are local experiment or upstream-sync workspaces.
