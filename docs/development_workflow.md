# Development Workflow

This repository is the canonical public line for `wara886/AGI-saber`. The GitHub-facing project is Python-first.

## Source Of Truth

Use `/Users/yuan_dian/AI_project/AGI-saber-agent-platform` for all public commits and pushes.

```text
AGI-saber-agent-platform/
  apps/python-agent/          Python Agent implementation
  benchmarks/rag-benchmark/   RAG benchmark and evaluation scripts
  docs/                       Architecture, metrics, workflow, and iteration notes
```

The other local folders have narrower roles:

| Local folder | Role | Commit policy |
|---|---|---|
| `AGI-saber-agent-platform` | Public GitHub source of truth | Commit and push from here |
| `AGI-saber-python` | Python local debugging sandbox | Sync selected mature changes into `apps/python-agent` |
| `AGI-saber-python-upstream` | External upstream tracking mirror | Pull/compare upstream only; do not use as the public project source |
| `AGI-saber-rag-benchmark` | Benchmark development workspace | Sync stable scripts/results into `benchmarks/rag-benchmark` |

## Daily Iteration Flow

1. Prototype Python Agent changes in `AGI-saber-python` when local experimentation is convenient.
2. Copy only reviewed, public-ready files into `AGI-saber-agent-platform/apps/python-agent`.
3. Prototype benchmark changes in `AGI-saber-rag-benchmark`.
4. Copy stable benchmark scripts, configs, and non-sensitive results into `AGI-saber-agent-platform/benchmarks/rag-benchmark`.
5. Run the relevant checks:

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/apps/python-agent
python3 -m unittest discover -s tests -q

cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/benchmarks/rag-benchmark
/Users/yuan_dian/AI_project/AGI-saber-rag-benchmark/.venv/bin/python -m unittest tests.test_p0 -q
```

6. Scan for private or generated files before commit:

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform
git status --short
git grep -n -E 'ark-[0-9a-fA-F-]{20,}|ghp_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|gho_[A-Za-z0-9_]+|sk-[A-Za-z0-9]{20,}' HEAD -- . || true
git ls-files | rg '最终简历杀器|interview|面试|简历|\.env$|\.venv|\.cache|\.DS_Store|\.git/' || true
```

7. Commit small, readable iterations:

```bash
git add <files>
git commit -m "type: concise change summary"
git push origin main
```

## Benchmark Truth

The current benchmark truth lives in:

- `benchmarks/rag-benchmark/results/retrieval_metrics.json`
- `benchmarks/rag-benchmark/results/retrieval_error_analysis.json`
- `benchmarks/rag-benchmark/results/generation_metrics.json`
- `benchmarks/rag-benchmark/results/v2/retrieval_metrics.json`
- `benchmarks/rag-benchmark/results/v2/retrieval_error_analysis.json`
- `benchmarks/rag-benchmark/results/v2/generation_metrics.json`
- `docs/benchmark_report.md`

Current real metrics:

| Metric | v1 | v2 |
|---|---:|---:|
| Golden Queries | 50 | 150 |
| Avg relevant chunks/query | 1.00 | 7.95 |
| BM25(mixed) NDCG@10 | 0.1936 | 0.1964 |
| BGE-M3 Dense NDCG@10 | 0.4045 | 0.4295 |
| Equal Hybrid RRF NDCG@10 | 0.3407 | 0.3903 |
| Weighted Hybrid RRF best NDCG@10 | 0.4019 | 0.4338 |
| RAGAS faithfulness | 0.6651 | 0.6439 |
| RAGAS context_precision | 0.5700 | 0.5172 |
| RAGAS context_recall | 0.4833 | 0.3684 |

Do not claim `NDCG@10=0.86` or `0.87` for the current reproducible benchmark.
The latest real result is v2 `Weighted Hybrid RRF NDCG@10=0.4338`.

## Upstream Sync Rule

Use `AGI-saber-python-upstream` only to inspect external progress. When upstream has useful changes:

1. Read the upstream diff.
2. Select the needed files or ideas.
3. Re-implement or copy them into `AGI-saber-agent-platform/apps/python-agent`.
4. Run tests and privacy scans.
5. Commit under the clean `Yuan_Dian` history.

Do not merge or push upstream git history into this public repository.
