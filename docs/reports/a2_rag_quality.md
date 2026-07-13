# A2 RAG Quality Report

Run date: 2026-07-13

## Three-Layer Result

| Layer | Dataset / path | Result | Interpretation |
| --- | --- | --- | --- |
| Frozen retrieval benchmark | v2.19 artifact, 150 queries | NDCG@10 0.7246, Recall@10 0.6480, Hit@10 0.9800 | Offline retrieval-only source of truth |
| Direct RAG and answer gate | 49 curated cases through `/api/rag/query` | 49/49 passed in 45.7 s | Answerable, out-of-scope, and mixed gates behaved correctly |
| Online product retrieval | 150 v2 queries through Milvus/ES/Neo4j | NDCG@10 0.6604, Recall@10 0.5640, Hit@10 0.9867 | Real product backend and index result; average 2.77 s/query |

The online product result must not be reported as the offline `0.7246`. The
v2.19 final-score fusion is implemented in the product, but its candidate set is
produced by live Milvus, Elasticsearch, Neo4j, upload data, and current index
state rather than the frozen FAISS/BM25 benchmark artifacts.

## Controlled Checks

| Check | NDCG@10 | Hit@10 | Average latency | Decision |
| --- | ---: | ---: | ---: | --- |
| Online default, first 20 | 0.6475 | 0.9500 | 2.45 s | Baseline sample |
| Query rewrite disabled, same 20 | 0.6475 | 0.9500 | 2.81 s | No ranking change; do not change the product default based on this sample |
| Forced 200 candidates, same 20 | 0.5797 | 0.8500 | 3.60 s | Worse ranking and latency; reject direct offline parameter transplant |

## Product Defect Fixed

With the sidebar RAG toggle enabled, a pure real-time question such as
`杭州今天天气怎么样？` previously entered RAG and fell back to a generic answer.
The router now prioritizes a single unambiguous time, weather, web, or command
tool while preserving two boundaries:

- An explicit clarification choice of `查知识库` still forces RAG.
- Mixed questions containing `另外`, `顺便`, `同时`, `以及`, or `还有` are not
  reduced to one tool call that discards the other topic.

The normal-config full product acceptance suite passed `9/9` after this change,
including live Hangzhou weather and Tavily search with the RAG toggle enabled.

## Repeat Commands

```bash
cd apps/python-agent

.venv/bin/python scripts/verify_release_baseline.py

.venv/bin/python scripts/eval_user_experience_rag.py \
  --base-url http://127.0.0.1:8080 \
  --retrieve-only --fast-retrieve

.venv/bin/python scripts/eval_product_rag.py \
  --base-url http://127.0.0.1:8080

.venv/bin/python scripts/release_gate.py \
  --base-url http://127.0.0.1:8080 --rag-quality
```

Use `--candidate-top-k 200` only for controlled comparison. It is not the
recommended online default.
