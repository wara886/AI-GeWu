# Development Workflow

This repository is the canonical public line for `wara886/AGI-saber`.

## Source Of Truth

Use `/Users/yuan_dian/AI_project/AGI-saber-agent-platform` for all GitHub-facing commits.

```text
AGI-saber-agent-platform/
  apps/go-service/        Go service implementation
  apps/python-agent/      Python agent implementation
  benchmarks/rag-benchmark/
  docs/
```

The older local folders are working copies with narrower roles:

| Local folder | Role | Commit policy |
|---|---|---|
| `AGI-saber-agent-platform` | Public monorepo and GitHub source of truth | Commit and push from here |
| `AGI-saber-python` | Python local debugging sandbox | Do not push directly; sync selected changes into `apps/python-agent` |
| `AGI-saber-python-upstream` | External upstream tracking mirror | Pull/compare upstream only; do not use as public project source |
| `AGI-saber-go` | Go development/reference copy | Sync selected changes into `apps/go-service` |

## Daily Iteration Flow

1. Make public-ready changes in `AGI-saber-agent-platform`.
2. If a change was prototyped in `AGI-saber-python` or `AGI-saber-go`, copy only the reviewed files into the matching `apps/` module.
3. Run the relevant checks:

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/apps/go-service
go test ./...

cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/apps/python-agent
python3 -m unittest discover -s tests -q

cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/benchmarks/rag-benchmark
/Users/yuan_dian/AI_project/AGI-saber-rag-benchmark/.venv/bin/python -m unittest tests.test_p0 -q
```

4. Scan for private or generated files before commit:

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform
git status --short
git grep -n -E 'ark-[0-9a-fA-F-]{20,}|ghp_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|gho_[A-Za-z0-9_]+|sk-[A-Za-z0-9]{20,}' HEAD -- . || true
git ls-files | rg '最终简历杀器|interview|面试|简历|\.env$|\.venv|\.cache|\.DS_Store|\.git/' || true
```

5. Commit small, readable iterations:

```bash
git add <files>
git commit -m "type: concise change summary"
git push origin main
```

## Benchmark Truth

The current formal v1 benchmark truth lives in:

- `benchmarks/rag-benchmark/results/retrieval_metrics.json`
- `benchmarks/rag-benchmark/results/retrieval_error_analysis.json`
- `benchmarks/rag-benchmark/results/generation_metrics.json`
- `docs/benchmark_report.md`

Current real metrics:

| Metric | Value |
|---|---:|
| BM25(mixed) NDCG@10 | 0.1936 |
| BGE-M3 Dense NDCG@10 | 0.4045 |
| Equal Hybrid RRF NDCG@10 | 0.3407 |
| Weighted Hybrid RRF best NDCG@10 | 0.4019 |
| RAGAS faithfulness | 0.6651 |
| RAGAS context_precision | 0.5700 |
| RAGAS context_recall | 0.4833 |

Do not claim `NDCG@10=0.86` for the current reproducible v1 benchmark.

## Upstream Sync Rule

Use `AGI-saber-python-upstream` only to inspect external progress. When upstream has useful changes:

1. Read the upstream diff.
2. Select the needed files or ideas.
3. Re-implement or copy them into `AGI-saber-agent-platform`.
4. Run tests and privacy scans.
5. Commit under the clean `Yuan_Dian` history.

Do not merge or push upstream git history into this public repository.

