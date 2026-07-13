# AGI-Saber

AGI-Saber is an AI learning and research assistant for programmers and
technical teams. It combines evidence-grounded knowledge retrieval, controlled
tool execution, user-isolated memory, recoverable task traces, and installable
skills in one local web client.

![AGI-Saber desktop client](docs/assets/client-desktop.jpg)

## What is implemented

- **Hybrid RAG**: Milvus dense retrieval, Elasticsearch BM25, and Neo4j graph
  recall with RRF, metadata-aware ranking, local reranking, source cards, answer
  admission, and general-model fallback when the library has no evidence.
- **Agent routing**: chat, knowledge retrieval, web search, direct tools,
  ReAct, learning plans, and multi-agent execution; ambiguous requests expose
  three focused choices plus custom input instead of silently choosing a path.
- **Memory**: short-term conversation state, automatic conversation summary,
  long-term semantic memory, preferences, lifecycle consolidation, quarantine,
  metadata tags, and strict per-user isolation.
- **Observable runtime**: structured SSE events, a unified process panel,
  task snapshots, graph timelines, replay, status-only resume, cancellation,
  retry, fallback, and user-owned trace APIs.
- **Hardened execution**: Docker sandbox with command allowlisting, risk
  classification, timeout and output limits, `--network none`, read-only root,
  dropped capabilities, PID/CPU/memory limits, and Kafka audit events.
- **SkillHub**: curated GitHub skills are pinned by commit and SHA-256, validated
  before installation, stored in isolated directories, progressively disclosed
  only when matched, and can be enabled, disabled, or fully uninstalled.
- **Versioned documents**: upload PDF/Markdown/text, inspect indexed chunks,
  persist generated Markdown reports, reopen prior output, and create new
  document versions without duplicate entries.

## Verified engineering scenario

The tracked non-imaging optics workflow is a reproducible product path:

```text
CPC research note
  -> upload and index
  -> Milvus + Elasticsearch + Neo4j retrieval
  -> Docker calculation of Cmax = 1 / sin(theta_a)^2
  -> user-owned task trace
  -> versioned Markdown research report
  -> temporary index cleanup
```

The live acceptance run retrieved the uploaded source, calculated ideal `Cmax`
values of `33.1634`, `8.5486`, and `4.0000` for 10, 20, and 30 degrees, saved
the report to the document library, and removed all temporary RAG chunks. See
[Research Workflow](docs/research_workflow.md).

## Architecture

```mermaid
flowchart LR
    UI[Web client] --> API[FastAPI and SSE]
    API --> ROUTER[Intent and mode router]
    ROUTER --> CHAT[General chat]
    ROUTER --> RAG[Hybrid RAG]
    ROUTER --> TOOLS[Tools and ReAct]
    ROUTER --> AGENTS[Multi-agent DAG]

    RAG --> MILVUS[Milvus]
    RAG --> ES[Elasticsearch]
    RAG --> NEO4J[Neo4j]
    RAG --> PG[(PostgreSQL)]

    TOOLS --> SANDBOX[Docker sandbox]
    TOOLS --> WEB[Tavily and MCP]
    CHAT --> MEMORY[Memory and context assembly]
    RAG --> MEMORY
    TOOLS --> MEMORY

    MEMORY --> PG
    API --> TRACE[Snapshots, trace, replay, resume]
    TRACE --> PG
    API --> KAFKA[Kafka audit]
    SKILLS[SkillHub] --> ROUTER
```

More detail: [Architecture](docs/architecture.md).

## Quality truth

Metrics are kept in separate layers so offline retrieval numbers are not
presented as end-to-end answer quality.

| Layer | Dataset and scope | Verified result |
| --- | --- | --- |
| Offline v2.19 | 1,500 documents, 18,307 chunks, 150 queries, retrieval-only | `NDCG@10 0.7246`, `Recall@10 0.6480`, `Hit@10 0.9800` |
| Online product retrieval | 150 live API queries through current stores | `NDCG@10 0.6604`, `Recall@10 0.5640`, `Hit@10 0.9867` |
| Product RAG gate | 49 curated user-experience cases | `49/49` passed |
| Unit suite | Python runtime | `289` passed |
| Release acceptance | Chat, intent, fallback, upload/RAG, memory, multi-agent, SkillHub | `8/8` passed |

The offline artifact is frozen and verified by
`scripts/verify_release_baseline.py`. See [RAG Quality Policy](docs/rag_quality_policy.md)
for metric boundaries and [Benchmark Report](docs/benchmark_report.md) for the
experiment record.

## Quick start

### Full local feature path

This mode keeps the Python process on the host and runs infrastructure in
Docker, allowing each command tool invocation to use a fresh Docker sandbox.

```bash
cd apps/python-agent
cp .env.example .env

docker compose up -d postgres elasticsearch etcd minio milvus kafka neo4j

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Configure a real LLM key and, for full vector retrieval, the local BGE-M3 path
in `.env`. Then open [http://127.0.0.1:8080](http://127.0.0.1:8080).

### Containerized application

```bash
cd apps/python-agent
cp .env.example .env
docker compose up -d --build
```

In this mode the application already runs inside a locked-down container, so
the command tool defaults to the restricted local backend. Do not mount the
host Docker socket into the application container for convenience.

## Verification

With the client running:

```bash
cd apps/python-agent

# Fast smoke
.venv/bin/python scripts/client_smoke.py \
  --base-url http://127.0.0.1:8080

# Complete local release gate
.venv/bin/python scripts/release_gate.py \
  --base-url http://127.0.0.1:8080 \
  --rag-quality

# Reproducible optics workflow
.venv/bin/python scripts/research_workflow_smoke.py \
  --base-url http://127.0.0.1:8080
```

The release gate compiles the runtime, runs all unit tests, verifies the frozen
benchmark, checks whitespace, and executes the client, trace/recovery, SkillHub,
research workflow, 49-case RAG, and complete release acceptance suites.

## Repository map

```text
apps/python-agent/
  frontend/                 single-page client
  internal/agent/           routing, runtime, memory, orchestration
  internal/rag/             hybrid retrieval and ranking
  internal/sandbox/         command policy and execution backends
  internal/skills/          curated SkillHub lifecycle
  scripts/                  import, benchmark, smoke, and release gates
benchmarks/rag-benchmark/   frozen corpus, queries, and promoted experiments
docs/                       architecture, runbooks, policies, and stage reports
```

## Documentation

- [Demo and operations runbook](docs/demo_runbook.md)
- [SkillHub lifecycle and security](docs/skillhub.md)
- [Research workflow](docs/research_workflow.md)
- [Go alignment status](docs/go_alignment_status.md)
- [Line A completion plan](docs/line_a_execution_plan.md)

Secrets, local model paths, generated reports, installed Skill content, and
runtime evaluation output are intentionally excluded from Git.
