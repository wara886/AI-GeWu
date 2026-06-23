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

## Local Workspace Roles

| Local path | Role |
|---|---|
| `/Users/yuan_dian/AI_project/AGI-saber-agent-platform` | GitHub publishing repository. Public-ready Python code and benchmark docs are committed here. |
| `/Users/yuan_dian/AI_project/AGI-saber-python` | Python local debugging workspace. Mature changes are synced into `apps/python-agent`. |
| `/Users/yuan_dian/AI_project/AGI-saber-python-upstream` | External upstream tracking mirror. Used only for comparison and sync research. |
| `/Users/yuan_dian/AI_project/AGI-saber-rag-benchmark` | Benchmark development workspace. Stable benchmark changes are synced into `benchmarks/rag-benchmark`. |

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

## Current Benchmark Truth

The current reproducible v1 benchmark is based on real technical documents and should be reported conservatively.

| Item | Value |
|---|---:|
| Documents | 1,500 |
| Chunks | 18,307 |
| Golden Queries | 50 |
| Best formal retriever | BGE-M3 Dense |
| BGE-M3 Dense NDCG@10 | 0.4045 |
| BM25 mixed-tokenizer NDCG@10 | 0.1936 |
| Equal Hybrid RRF NDCG@10 | 0.3407 |
| Weighted Hybrid RRF best NDCG@10 | 0.4019 |
| RAGAS faithfulness | 0.6651 |
| RAGAS context_precision | 0.5700 |
| RAGAS context_recall | 0.4833 |

The current v1 result must not be described as `NDCG@10=0.86`. Golden Queries v2 is implemented as a parallel benchmark path with 150 queries, multi-chunk labels, at least 30 reviewed rows, and independent `results/v2/` outputs; v2 metrics are reported only after generation, review, and rerun are complete.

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
/Users/yuan_dian/AI_project/AGI-saber-rag-benchmark/.venv/bin/python -m unittest tests.test_p0 -q
```

## Public Scope

This repository is for the Python Agent and RAG benchmark. Local experiment folders, upstream mirrors, generated indexes, virtual environments, API keys, and private resume/interview documents are excluded from the public GitHub branch.
