# Research Workflow

AGI-Saber includes a reproducible non-imaging optics workflow that exercises
the product as an engineering system rather than as an isolated chatbot demo.

## Workflow

1. Upload the tracked CPC design note through `/api/upload`.
2. Retrieve the concentration formula and assumptions through product RAG.
3. Calculate three acceptance-angle cases through the `exec_command` tool and
   the hardened Docker sandbox.
4. read the user-owned task trace through `/api/tasks/{task_id}/trace`.
5. Assemble and persist a Markdown research report in the versioned document
   store through `/api/documents`.
6. Reopen the report and delete the temporary RAG chunks.

The generated report remains available in the client document library. Running
the workflow again creates a new version of the same report instead of adding a
duplicate document.

## Run

Start the client and its infrastructure, then run:

```bash
cd apps/python-agent
.venv/bin/python scripts/research_workflow_smoke.py \
  --base-url http://127.0.0.1:8080
```

Machine-readable evidence is written to
`apps/python-agent/results/research_workflow_smoke.json`; the rendered Markdown
artifact is written to `apps/python-agent/results/cpc_research_report.md`.

This workflow is also part of `scripts/release_gate.py --base-url ...`.

## Boundary

The calculation verifies an ideal etendue limit. It deliberately does not claim
to replace ray tracing, tolerance analysis, optical material characterization,
or laboratory validation. Those are the next domain extensions, not hidden
assumptions in this demo.
