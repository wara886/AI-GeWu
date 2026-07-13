# A5 Research Workflow Acceptance

## Goal

Turn the existing RAG, Docker sandbox, trace, and document capabilities into a
single reproducible non-imaging optics engineering workflow.

## Acceptance criteria

- The tracked CPC source is uploaded and indexed through the real client API.
- The uploaded source appears in the retrieved evidence.
- The numerical comparison runs in the Docker backend, not the host process.
- The task trace retains the successful sandbox call.
- A Markdown report is persisted and can be reopened from the document API.
- Repeated runs version the report rather than duplicating it.
- Temporary uploaded RAG chunks are deleted after the artifact is saved.

## Evidence

Run `scripts/research_workflow_smoke.py` against the live client. The script
emits `RESEARCH_WORKFLOW_OK` only when every criterion above is satisfied and
writes the exact IDs, routes, timings, values, trace count, and cleanup count to
`results/research_workflow_smoke.json`.

Expected ideal values:

| Acceptance half-angle | Cmax |
| ---: | ---: |
| 10 degrees | 33.1634 |
| 20 degrees | 8.5486 |
| 30 degrees | 4.0000 |

## Verified result

Verified against `http://127.0.0.1:8080` on 2026-07-13:

- Retrieval routes: Milvus, Elasticsearch, and Neo4j
- Retrieved results: 12; the first three chunks came from the uploaded source
- Sandbox backend: Docker; calculation duration: 317 ms
- Task trace events: 3; final status: completed
- Persisted report: `doc_bff9b30b9b61965b`, version 3
- Temporary RAG cleanup: 10 chunks deleted
- Full release gate: 300 unit tests plus client, trace, SkillHub, research,
  and release acceptance checks passed
