# Architecture

AGI-saber is organized as a practical Agent system rather than a single prompt wrapper.

## Logical Flow

```text
User Request
  -> Router
  -> Chat / RAG / Tool / ReAct mode
  -> Memory context assembly
  -> Retrieval or tool execution
  -> LLM generation
  -> State update and observable result
```

## Main Layers

1. Interface layer: frontend demo, HTTP handlers, and request/response contracts.
2. Agent layer: router, planner, executor, generator, and tool orchestration.
3. Knowledge layer: document chunks, vector retrieval, BM25 retrieval, graph recall, and ranking fusion.
4. Memory layer: short-term session state, long-term memory, preference memory, and graph memory.
5. Runtime layer: timeout, retry, fallback, sandbox execution, and state snapshots.
6. Evaluation layer: Golden Queries, exact chunk metrics, doc-level auxiliary metrics, retrieval diagnostics, and RAGAS.

## Why This Architecture

General LLMs are strong at language generation but weak at private knowledge, reproducible sourcing, long-running tool workflows, and measurable quality. AGI-saber adds explicit knowledge grounding, managed memory, controlled tool execution, and benchmark feedback loops.

The current benchmark shows that hybrid retrieval should be evaluated rather than assumed. BGE-M3 Dense is the current best formal retriever because the query set is Chinese while most official documents are English. BM25(mixed) improves keyword matching, but it remains weaker than multilingual Dense retrieval under this cross-language setting.

