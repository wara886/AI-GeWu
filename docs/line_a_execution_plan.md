# Line A Project Completion Plan

This plan closes the project as a reproducible product rather than adding another
set of isolated features. Each stage has its own verification, commit, and push.

## Current Baseline

- Branch: `main`, synchronized with `origin/main` before A0.
- Python unit suite: 295 tests passing on 2026-07-13.
- Infrastructure available locally: PostgreSQL, Milvus, Elasticsearch, Neo4j,
  Kafka, and Docker sandbox.
- RAG benchmark source of truth: v2.19 retrieval-only, `NDCG@10=0.7246`,
  `Recall@10=0.6480`, `Hit@10=0.9800`.
- Existing product capabilities: chat, hybrid RAG, uploads, tools, SSE, memory,
  snapshots, Docker sandbox, and curated SkillHub.

## Stages

| Stage | Objective | Required verification | Exit artifact |
| --- | --- | --- | --- |
| A0 | Freeze release truth and CI | Unit tests, compile, baseline verifier | Local release gate and CI workflow template |
| A1 | Cover the complete user journey | Core smoke plus full release acceptance | Versioned acceptance report |
| A2 | Separate retrieval, RAG gate, and product-answer quality | v2.19 artifact check and curated product RAG regression | RAG quality report and policy |
| A3 | Make execution auditable and recoverable | Trace contract, failure, retry, replay, and resume tests | Structured task trace API |
| A4 | Prove SkillHub lifecycle and progressive disclosure | Install, enable, match, trace, disable, uninstall | Skill lifecycle report |
| A5 | Demonstrate a real research workflow | Document ingest, evidence retrieval, sandbox calculation, report artifact | Non-imaging optics research demo |
| A6 | Ship the release package | Fresh-start runbook, screenshots, final release gate | Updated README and release report |

## Completion status

| Stage | Status | Commit |
| --- | --- | --- |
| A0 | Complete | `583a64e` |
| A1 | Complete | `6073461` |
| A2 | Complete | `8aaf586` |
| A3 | Complete | `1ed32b3` |
| A4 | Complete | `25c94bc` |
| A5 | Complete | `07a5d2e` |
| A6 | Complete | final release commit |

## Dynamic Adjustment Rule

If a stage exposes a product defect, fix and retest it inside that stage. Do not
advance on a red gate, and do not change an already verified user workflow unless
the failing evidence requires it.

## Metric Boundary

The v2.19 result is a strict chunk-level retrieval-only experiment. It is not a
generation score and does not justify claims of aggregate `NDCG@10=0.76`, `0.83`,
or `0.86`. Generation quality and client behavior use separate acceptance gates.

The checked-in Actions template lives at `docs/ci/python-agent.yml`. The current
GitHub OAuth credential cannot update `.github/workflows` without the `workflow`
scope, so local stage pushes use `scripts/release_gate.py`; the template can be
activated after that repository permission is granted.
