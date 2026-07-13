# Go Alignment Status

Last updated: 2026-07-13

Reference: local `/Users/yuan_dian/AI_project/AGI-saber-go`, synchronized with
`AGI-Core/AGI-saber@85de75d` on branch `main`.

The Python product prioritizes user experience and measurable RAG quality over
line-for-line Go parity. "Aligned" below means equivalent user capability, not
an identical internal implementation.

## Aligned capabilities

| Area | Python status | Evidence |
| --- | --- | --- |
| Chat, RAG, tool, ReAct routing | Aligned for primary client paths | Full release acceptance |
| Structured SSE and process UI | Aligned, with Python-specific event adapter | Client smoke and browser check |
| Think/action/observation display | Aligned | Unified process panel |
| Hybrid Milvus/ES/Neo4j RAG | Aligned and benchmarked separately | v2.19 artifact and live gates |
| Upload and versioned documents | Aligned | Upload/RAG/read acceptance |
| Docker/local/mock sandbox | Aligned; Python host mode has a hardened Docker path | Sandbox smoke and research workflow |
| Snapshot, trace, replay, resume | Aligned for status-only safe resume | Trace/recovery smoke |
| Memory lifecycle and quarantine | Mostly aligned | Unit and user-isolation acceptance |
| SkillHub UI and local lifecycle | Aligned for curated installs | Two pinned GitHub skill lifecycle tests |
| Health and dependency status | Aligned | `/health`, `/ready`, `/api/status` |

## Intentional differences

| Area | Go reference | Python product |
| --- | --- | --- |
| Frontend | Vue component application | Single-file client with the same main UX surfaces |
| Skill discovery | Optional live GitHub search | Curated allowlist with pinned commit and SHA-256 |
| RAG evaluation | Product implementation and docs | Frozen offline benchmark plus live 150-query, 49-case, and release gates |
| Unknown knowledge | Depends on route behavior | Falls back to the general model and marks diagnostics |
| Ambiguous learning intent | Direct route selection | Three candidate actions plus custom input |

The curated SkillHub is deliberate: arbitrary GitHub clone-and-execute would
expand the supply-chain attack surface and make releases non-reproducible.

## Remaining Go-only depth

| Priority | Gap | Product impact | Recommended decision |
| --- | --- | --- | --- |
| P1 | True topological DAG scheduler with `RaceGroup` first-success-wins | Python exposes graph traces and multi-agent execution but does not implement the Go race scheduler | Add only when a measured multi-source latency case justifies it |
| P2 | Neo4j `GraphMemory` with `FOLLOWS` / `SIMILAR_TO` evolution and graph-aware consolidation | Python memory has tags, lifecycle consolidation, quarantine, and isolation, but no memory graph | Add for long-running research-project continuity, with user isolation tests |
| P3 | Persistent sandbox workspace and `sandbox_ready` artifact directory | Python command execution returns structured stdout/stderr; research reports persist in the document library | Add when tasks need multiple dependent files rather than one calculation |
| P4 | Exact route and JSON contract parity | No current client blocker because the Python UI uses its own adapter | Maintain only if one frontend must swap between runtimes |

These gaps do not block the current Python release. They are runtime-depth
extensions, not hidden claims in the README.

## Release position

The Python product is stronger in repeatable RAG evaluation, ambiguous-intent
UX, knowledge-miss fallback, and the verified evidence-to-sandbox-to-report
workflow. The Go reference remains stronger in race scheduling and graph-memory
depth.
