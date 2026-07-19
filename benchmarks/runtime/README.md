# Runtime benchmark

The graph runtime benchmark compares a fixed serial I/O fixture with the same
four independent nodes scheduled by `GraphRuntime(max_parallel=2)`. It also
checks retry propagation and snapshot resume without replaying a completed
side-effect node.

Run from `apps/python-agent`:

```bash
.venv/bin/python scripts/benchmark_graph_runtime.py \
  --output ../../benchmarks/runtime/results/graph_runtime_alignment_20260718.json
```

This is a deterministic scheduler benchmark, not a live LLM or external API
latency claim.
