# AGI-saber Agent Platform

AGI-saber is a technical knowledge-base Agent platform that combines Retrieval-Augmented Generation, long-term memory, tool calling, sandboxed execution, and a reproducible RAG benchmark.

This repository is a clean public monorepo rebuilt from the local AGI-saber worktree. It does not preserve upstream AGI-Core commit history, local API keys, virtual environments, cache folders, or private resume artifacts.

## Repository Layout

```text
apps/
  python-agent/          Python Agent runtime and local demo service
  go-service/            Go service implementation and HTTP interface layer

benchmarks/
  rag-benchmark/         Reproducible benchmark for corpus, retrieval, and generation quality

docs/
  architecture.md        System design and data flow
  benchmark_report.md    Current benchmark result and interpretation
  development_log.md     Public iteration log
```

## Core Capabilities

- Hybrid RAG design: dense semantic retrieval, BM25 keyword retrieval, graph-aware recall, and RRF-style fusion.
- Agent memory: short-term conversation context, long-term semantic memory, preferences, and graph memory.
- Harness runtime: tool calling, timeout, retry, fallback, state snapshots, and sandbox isolation.
- Reproducible evaluation: fixed-source corpus, provenance-preserving chunks, Golden Queries, retrieval metrics, and RAGAS generation metrics.

## Current Benchmark

Formal v1 uses 1,500 official/open-source technical documents, 18,307 chunks, and 50 LLM-assisted Golden Queries with 10 stratified reviewed rows.

Retrieval:

| Method | NDCG@10 |
|---|---:|
| BM25(mixed tokenizer) | 0.1936 |
| BGE-M3 Dense | 0.4045 |
| Equal Hybrid RRF | 0.3407 |
| Weighted Hybrid RRF best | 0.4019 |

Generation with the selected Dense retriever and Xiaomi Mimo judge:

| Metric | Score |
|---|---:|
| faithfulness | 0.6651 |
| context_precision | 0.5700 |
| context_recall | 0.4833 |

Important boundary: do not claim `NDCG@10=0.86` for the current local formal v1 benchmark. The reproducible best retrieval result is `BGE-M3 Dense NDCG@10=0.4045`; Weighted Hybrid is close but still slightly below Dense.

## Quick Start

Python Agent:

```bash
cd apps/python-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Go service:

```bash
cd apps/go-service
go mod download
go run ./cmd/server
```

RAG benchmark:

```bash
cd benchmarks/rag-benchmark
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/05_retrieval_eval.py
```

Some benchmark stages require `MIMO_API_KEY` for Golden Query generation or RAGAS judge calls. Use `.env.example` as a template; never commit real keys.

## Public Data Policy

The benchmark keeps the formal corpus and chunk files because they are derived from public official/open-source documentation and include provenance fields. Large rebuildable artifacts such as FAISS indexes, BM25 pickle files, local source caches, and virtual environments are intentionally excluded.

## License and Attribution

See module-level files and `benchmarks/rag-benchmark/data/ATTRIBUTIONS.md` for source attribution and license notes.

