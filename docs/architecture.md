# Architecture

AGI-Saber is split into explicit product, decision, knowledge, execution,
memory, and quality layers. The LLM generates language; it does not own routing,
security policy, persistence, or release truth.

## Request path

```mermaid
sequenceDiagram
    actor User
    participant UI as Web client
    participant API as FastAPI / SSE
    participant Router as Intent router
    participant Context as Context assembly
    participant Runtime as Agent runtime
    participant Store as PostgreSQL

    User->>UI: message and optional mode
    UI->>API: chat or stream request
    API->>Router: rules, mode state, history, confidence
    alt ambiguous intent
        Router-->>UI: three candidates plus custom input
    else executable request
        Router->>Context: recent turns, summary, memory, skills
        Context->>Runtime: bounded execution context
        Runtime->>Runtime: chat, RAG, tool, ReAct, or subagents
        Runtime->>Store: snapshot and user-owned trace
        Runtime-->>UI: structured events and final answer
    end
```

Unambiguous time, weather, web, and command requests keep their direct tool
route even when the knowledge switch is enabled. Explicit knowledge selection
forces RAG. A RAG miss falls back to the general model instead of refusing an
answer, while diagnostics preserve that the answer is not library-grounded.

## Hybrid RAG

```mermaid
flowchart LR
    Q[Query] --> META[Rule-based metadata tags]
    META --> VARIANTS[Bounded query variants]
    VARIANTS --> M[Milvus dense]
    VARIANTS --> E[Elasticsearch BM25]
    VARIANTS --> G[Neo4j graph recall]
    M --> RRF[RRF fusion]
    E --> RRF
    G --> RRF
    RRF --> BOOST[Upload and metadata boost]
    BOOST --> RERANK[Local reranker]
    RERANK --> GATE[Answer admission]
    GATE --> CONTEXT[Bounded cited context]
    CONTEXT --> LLM[Answer generation]
```

PostgreSQL is the source of chunk content and document metadata. Milvus, ES,
and Neo4j are retrieval indexes. Route failures are reported independently;
available routes continue and the answer gate decides whether evidence is
sufficient.

## Runtime and recovery

Each non-trivial request receives a task ID. Runtime state records mode, phase,
graph nodes and edges, steps, tool result, error, replan decision, and timeline.
Snapshots are scoped by `user_id`; list, detail, trace, replay, and resume all
enforce ownership. Status-only resume never repeats a side-effecting tool call.

SSE sends typed events such as `stage`, `graph_ready`, `node_start`, `step`,
`node_done`, `tool_call`, `rag_result`, `token`, and `done`. The client renders
these into one collapsible process panel rather than mixing internal events into
the final answer.

## Memory and context

- Short-term turns keep immediate conversational continuity.
- Automatic summaries compress older conversation after the configured trigger.
- Long-term facts and preferences are stored per user and consolidated by
  similarity, importance, and lifecycle rules.
- Metadata tags preserve memory category and slot hints; graph-memory evolution
  remains a Go-reference capability, not a Python release claim.
- Quarantine controls exclude suspect memories without deleting audit history.
- Runtime context assembly has explicit budgets for history, memory, tools, and
  skills to prevent unbounded prompt growth.

## Tool and Skill security

The command tool validates input before selecting a backend. Blocked rules do
not execute; warning-level commands require confirmation. The Docker backend
uses no network, read-only root, temporary writable storage, dropped
capabilities, no-new-privileges, and CPU/memory/PID/time/output limits.

SkillHub is curated, not an arbitrary clone-and-run interface. Remote content is
pinned by commit, verified by SHA-256 and manifest rules, stored under an
isolated root, and disclosed to the prompt only after a deterministic match.

## Persistence

| Store | Responsibility |
| --- | --- |
| PostgreSQL | documents, versions, RAG chunks, user memory, snapshots |
| Milvus | dense vector index |
| Elasticsearch | BM25 index |
| Neo4j | knowledge and memory graph |
| Kafka | structured audit events |

## Quality gates

The project keeps offline retrieval, live retrieval, answer behavior, and UI
acceptance separate. `scripts/release_gate.py` is the local release authority;
it verifies the frozen metric artifact and then exercises the running product.
See `docs/rag_quality_policy.md` for exact boundaries.
