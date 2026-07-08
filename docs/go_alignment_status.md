# Go Alignment Status

Last updated: 2026-07-08

This document tracks the Python agent runtime alignment against the local Go reference implementation at `/Users/yuan_dian/AI_project/AGI-saber-go`.

## Completed

| Priority | Area | Status | Verification |
| --- | --- | --- | --- |
| P1 | Sandbox command execution | Done | Docker/local/mock backends, allowlist validation, resource limits, `/api/sandbox/status`, P0 tests, command smoke |
| P2 | Prompt context constraints | Done | Required constraints preserved for chat/tool/RAG/ReAct, tiny-budget regression test, full P0 |
| P3 | Runtime stream events | Done | `graph_ready`, `node_start`, `step`, `node_done`, `replan` emitted from task snapshots, stream smoke |
| P4 | Document library frontend | Done | `/api/documents` list/read/ingest wired into client, frontend tests, API smoke |
| P5 | Go-compatible SSE event display | Done | Client renders `route`, `tool_call`, `rag_result`, runtime graph events, memory events; frontend tests and stream smoke |
| P6 | Product RAG v2.19 rerank fusion | Done | Benchmark artifact check confirms v2.19 > v2.5; productized group/metadata final-score fusion with config/env tests |
| P7 | End-to-end client smoke path | Done | `scripts/client_smoke.py` covers frontend load, status, tools, sandbox command via SSE chat, documents, cancel; P0 contract test |

## Current Functional Coverage

| Capability | Python runtime status | Go parity |
| --- | --- | --- |
| Chat / RAG / tool / ReAct routing | Implemented | Mostly aligned |
| Go-compatible response shape | Implemented for main chat paths | Mostly aligned |
| SSE streaming | Implemented with Go-compatible runtime events | Mostly aligned |
| Versioned document library | Implemented | Mostly aligned |
| Sandbox execution | Implemented with Docker/local/mock | Mostly aligned |
| Health/readiness endpoints | Implemented | Mostly aligned |
| Memory quarantine controls | Implemented | Mostly aligned |
| Product RAG ranking | v2.19 group/metadata final-score fusion implemented behind reranker config | Mostly aligned |
| Frontend user flow | Usable demo client | Partially aligned; Python client has its own UI |

## Remaining Gaps

| Priority | Gap | Why it matters | Suggested next test |
| --- | --- | --- | --- |
| P8 | Exact Go API contract audit | Catches subtle field naming or status-code drift | Compare Go handler routes against Python handler routes with a route/JSON fixture table |
| P9 | ReAct snapshot resume depth | Python has snapshots, but long interrupted workflows need more recovery fixtures | Simulate partial graph failure, reload snapshot, continue execution |
| P10 | Production deployment polish | Docker works, but release docs and env examples need final pass | Fresh clone + docker compose runbook on a clean environment |

## Verified P5 Stream Smoke

Request:

```bash
curl -sS -N -X POST http://127.0.0.1:8080/api/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"执行命令: echo p5-ok","selected_tools":["exec_command"],"explicit":true,"user_id":"p5_smoke"}'
```

Observed event sequence included:

```text
start, stage, graph_ready, node_start, step, node_done, route, tool_call, token, delta, final, done
```

## Notes

- The root `README.md` is intentionally left as the Go-style project README per repository publishing preference.
- Python-specific runtime notes remain under `apps/python-agent/README.md` and `docs/demo_runbook.md`.
- P6 ports the benchmark-proven v2.19 rerank fusion path into product RAG. It only changes ranking
  when local reranking is enabled; no-rerank retrieval keeps the existing order.
  Local artifacts show v2.19 `NDCG@10=0.7246`, above v2.5 `NDCG@10=0.6420`.
- P7 adds a repeatable local client smoke script. It uses a sandbox tool-mode chat request to avoid
  spending LLM tokens during frequent regression runs.
- All P2-P7 commits were pushed to `https://github.com/wara886/AGI-saber.git` on branch `main`.
