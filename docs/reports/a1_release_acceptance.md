# A1 Release Acceptance

Run date: 2026-07-13

Base URL: `http://127.0.0.1:8080`

Profile: full, including live weather and Tavily search

## Result

`9/9` product checks passed after fixing explicit-memory visibility.

| Check | Result | Duration | Evidence |
| --- | --- | ---: | --- |
| Dependencies | Pass | 37 ms | PostgreSQL, Milvus, Elasticsearch, Neo4j, Kafka connected; Docker sandbox and vector search ready |
| Generic chat | Pass | 2.11 s | Non-RAG request stayed in `chat` mode |
| Intent and learning context | Pass | 29.51 s | Three clarification choices; Docker/K8s topic inherited; five RAG sources |
| RAG general fallback | Pass | 2.35 s | Knowledge miss answered by general model without refusal |
| Upload and RAG | Pass | 8.52 s | Markdown upload produced two chunks and appeared in answer sources |
| Memory isolation | Pass | 2.71 s | User A memory persisted; user B received no leaked memory |
| Multi-agent | Pass | 19.09 s | Seven process steps; internal draft labels absent from final answer |
| Skill catalog | Pass | 5 ms | Four curated skills available |
| External tools | Pass | 4.09 s | Hangzhou weather and Tavily web search both succeeded |

## Defect Fixed

Explicit memory writes previously waited behind the slower LLM preference
extraction while both operations held the same lock. The response could say the
memory was saved before `/api/memory` could read it. Long-term persistence now
runs first, and the LLM call no longer holds the memory lock.

## Repeat

```bash
cd apps/python-agent
.venv/bin/python scripts/release_acceptance.py \
  --base-url http://127.0.0.1:8080 \
  --include-external
```

The script deletes its temporary uploaded RAG chunks in a `finally` block.
