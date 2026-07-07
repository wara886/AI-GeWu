# AGI-saber: Python Technical Knowledge Base Agent

AGI-saber is a Python-first AI learning assistant for programmers. It focuses on the full technical learning loop: asking questions, retrieving grounded knowledge, calling tools, maintaining memory, and evaluating retrieval/generation quality with reproducible RAG benchmarks.

The public repository is intentionally scoped to the Python Agent implementation and the RAG evaluation system.

## Repository Layout

```text
apps/
  python-agent/              Python Agent runtime, local frontend, tools, memory, RAG modules

benchmarks/
  rag-benchmark/             Real-document RAG benchmark, retrieval eval, generation eval, diagnostics

docs/
  architecture.md            System design and layer decomposition
  benchmark_report.md        Current reproducible benchmark results
  development_workflow.md    Local debugging, upstream sync, and GitHub publishing rules
  development_log.md         Public iteration log
```

## Workspace Roles

| Workspace | Role |
|---|---|
| `AGI-saber-agent-platform` | GitHub publishing repository. Public-ready Python code and benchmark docs are committed here. |
| `AGI-saber-python` | Python local debugging workspace. Mature changes are synced into `apps/python-agent`. |
| `AGI-saber-python-upstream` | External upstream tracking mirror. Used only for comparison and sync research. |
| `AGI-saber-rag-benchmark` | Benchmark development workspace. Stable benchmark changes are synced into `benchmarks/rag-benchmark`. |

## Architecture

```mermaid
flowchart TD
    U[User request] --> H[Python handler]
    H --> R[Agent router]
    R --> C[Chat mode]
    R --> Q[RAG mode]
    R --> T[Tool mode]
    R --> A[ReAct / multi-step agent mode]

    C --> M[Memory context assembly]
    Q --> RET[Retriever orchestration]
    T --> TOOLS[Tool calling]
    A --> PLAN[Planner / executor / observer loop]

    RET --> DENSE[Dense retrieval]
    RET --> BM25[BM25 keyword retrieval]
    RET --> GRAPH[Graph recall]
    DENSE --> FUSE[Ranking / fusion]
    BM25 --> FUSE
    GRAPH --> FUSE
    FUSE --> LLM[LLM generation]

    M --> LLM
    TOOLS --> LLM
    PLAN --> LLM
    LLM --> S[State update and response]
```

Natural-language flow:

1. The request enters the Python handler and is routed by intent.
2. Simple conversation uses chat history and memory context directly.
3. Knowledge questions trigger retrieval over chunked technical documents.
4. Tool tasks enter the tool-calling layer, where timeout, retry, and fallback can be applied.
5. Multi-step tasks use a ReAct-style planner/executor loop.
6. The final answer is generated with explicit context, then the runtime updates state and memory.

## Key Modules

| Module | Purpose |
|---|---|
| `apps/python-agent/internal/agent` | Agent routing and orchestration. |
| `apps/python-agent/internal/rag` | Retrieval-augmented generation pipeline. |
| `apps/python-agent/internal/memory` | Short-term and long-term memory interfaces. |
| `apps/python-agent/internal/tools` | Built-in tool calling layer. |
| `apps/python-agent/internal/llm` | LLM client abstraction. |
| `benchmarks/rag-benchmark/scripts` | Corpus processing, indexing, retrieval evaluation, generation evaluation, and error analysis. |

## Go Platform Alignment

This repository tracks the Python-first public implementation. The Go workspace remains the fuller
product shell, with authentication middleware, richer document-library APIs, memory governance,
HTTP middleware, cancelable runtime flows, and sandbox adapters. The Python agent is being aligned
incrementally where the capability improves the public demo/runtime without changing the repo scope.

Current alignment status:

| Area | Python status | Go parity |
|---|---|---|
| Chat / RAG / tool routing | Implemented with explicit mode controls and ReAct/tool paths. | Mostly aligned |
| RAG ingestion and retrieval | PostgreSQL + Elasticsearch + Milvus + Neo4j optional paths, upload boost, metadata boost, rerank hooks. | Mostly aligned |
| Streaming UX | SSE wrapper around synchronous runtime, staged status, post fallback. | Partial |
| Cancel flow | `/api/chat/cancel` and frontend stop button are available. | Aligned for basic cancellation |
| Mode conflict UX | Knowledge-base and tool selections are mutually exclusive in the frontend to avoid accidental misrouting. | Python-specific guard |
| Auth / multi-user isolation | Not included; runtime uses `default_user`. | Missing |
| Document library detail APIs | Upload/list/delete are implemented; create/detail/re-ingest library APIs remain limited. | Partial |
| Memory governance | Short-term, long-term, preference, and prompt-context assembly are present; quarantine/audit APIs are not. | Partial |
| Sandbox isolation | Tool abstraction exists; Docker/local/mock sandbox parity is not yet ported. | Missing |
| HTTP middleware hardening | FastAPI basics plus CORS; Go request-id/access-log/recover/auth stack is not ported. | Partial |

Alignment plan:

1. P0 user-flow parity: keep chat, upload, RAG, tool mode, cancel, and mode conflict behavior stable.
2. P1 document-library parity: add document create/detail/re-ingest endpoints and UI affordances.
3. P1 memory governance: expose quarantined/superseded memory views and repair actions.
4. P2 auth boundary: add optional local auth and user-scoped memory/document ownership.
5. P2 sandbox parity: port safe command validation and Docker/local/mock execution backends.
6. P3 streaming parity: emit real route, source, tool, observation, and final events from runtime internals.

## Current Benchmark Truth

The benchmark uses real official/open-source technical documents. v1 is retained as a strict
50-query baseline, while v2 is the latest 150-query multi-label benchmark run.

| Item | v1 | v2 |
|---|---:|---:|
| Documents | 1,500 | 1,500 |
| Chunks | 18,307 | 18,307 |
| Golden Queries | 50 | 150 |
| Reviewed rows | 10 | 49 Codex-assisted |
| Avg relevant chunks/query | 1.00 | 7.95 |
| Best retriever | BGE-M3 Dense | BGE-M3 weighted Hybrid RRF |
| BM25 mixed-tokenizer NDCG@10 | 0.1936 | 0.1964 |
| BGE-M3 Dense NDCG@10 | 0.4045 | 0.4295 |
| Equal Hybrid RRF NDCG@10 | 0.3407 | 0.3903 |
| Weighted Hybrid RRF best NDCG@10 | 0.4019 | 0.4338 |
| RAGAS faithfulness | 0.6651 | 0.6439 |
| RAGAS context_precision | 0.5700 | 0.5172 |
| RAGAS context_recall | 0.4833 | 0.3684 |

The current formal baseline must not be described as `NDCG@10=0.86` or `0.87`. The v2 formal
baseline is `Weighted Hybrid RRF NDCG@10=0.4338` with best params
`dense_weight=1.0`, `bm25_weight=0.3`, `rrf_k=20`, `fetch_multiplier=5`.

Latest retrieval-only experiments:

| Experiment | Best retriever | NDCG@10 | Recall@10 | Note |
|---|---|---:|---:|---|
| v2.1 | Weighted Hybrid + BGE reranker | 0.5901 | 0.5009 | Retrieval-only, provisional generation/RAGAS was run separately |
| v2.2 | Weighted Hybrid + doc-window + BGE reranker | 0.6120 | 0.5275 | Retrieval-only, generation not rerun |
| v2.3 | Candidate grid best: Weighted Hybrid + doc-window + BGE reranker | 0.6163 | 0.5310 | Retrieval-only, generation/RAGAS not rerun |
| v2.4 | Deterministic variants/routes no-rerank check | 0.4383 best plain weighted hybrid; routes path 0.2665 | 0.3858 best plain weighted hybrid; routes path 0.2649 | Routes were evaluated and should not be a default strategy |
| v2.5 | Weighted Hybrid + doc-window + fused BGE reranker | 0.6420 | 0.5678 | Retrieval-only, reranker score fused with candidate score; generation/RAGAS not rerun |

Metric interpretation:

| Metric | Meaning | Current v2.5 reading |
|---|---|---|
| Hit@10 | Top 10 contains at least one relevant chunk. | 0.9400, so most queries find some evidence. |
| Recall@10 | Share of all graded relevant chunks recovered in top 10. | 0.5678, so evidence coverage remains the main gap. |
| NDCG@10 | Ranking quality with graded relevance and position discount. | 0.6420, improved but not close to 0.86. |

The current bottleneck is split between final ranking and candidate acquisition. v2.5 shows that
pure cross-encoder reranker sorting leaves useful retrieval signal on the table; blending
`z(reranker_score) + 0.4 * z(candidate_score)` improves strict NDCG@10 from 0.6163 to 0.6420.
Low-ceiling failures are still concentrated in procedural, document-origin, and English-document
queries. v2.4 shows that broad deterministic query routes add too much noise, so they stay behind
explicit config. The next benchmark work should focus on formal fusion-grid tuning, heading-aware
parent chunks, stricter API-symbol/path recall, and low-ceiling label review before claiming higher
NDCG/Recall levels.

## Run The Python Agent

```bash
cd apps/python-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Use environment variables or local ignored config files for real credentials. Do not commit API keys.

## Run Core Checks

```bash
cd apps/python-agent
python3 -m unittest discover -s tests -q

cd ../../benchmarks/rag-benchmark
${RAG_BENCHMARK_PYTHON:-python3} -m unittest tests.test_p0 -q
```

## Public Scope

This repository is for the Python Agent and RAG benchmark. Local experiment folders, upstream mirrors, generated indexes, virtual environments, API keys, and private resume/interview documents are excluded from the public GitHub branch.
