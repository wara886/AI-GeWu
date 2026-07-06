# RAG Benchmark v2.4: Deterministic Routes Check

## Summary

v2.4 tested deterministic query variants and procedural/troubleshooting routes on the frozen v2 Golden Queries. The result is negative for the default retrieval path: broad route expansions reduce strict ranking quality, so they should not be enabled in product RAG by default.

This run is a retrieval-only no-rerank check. A `metadata_context` reranker run was started first, but it had mostly cold cache misses and was stopped after a few queries because it was running at roughly 20+ seconds per query. That incomplete run is not treated as a formal result.

## Command

```bash
python scripts/05_retrieval_eval.py \
  --benchmark-version v2 \
  --results-dir results/experiments/v2-4-p1-routes-no-rerank \
  --reuse-weighted-grid \
  --candidate-context-mode doc_window \
  --candidate-neighbor-window 3 \
  --candidate-max-n 200 \
  --enable-query-variants \
  --enable-query-routes \
  --max-query-variants 6
```

The weighted-grid parameters were reused from v2.3:

| Parameter | Value |
| --- | --- |
| dense_weight | 1.0 |
| bm25_weight | 0.3 |
| rrf_k | 10 |
| fetch_multiplier | 5 |

## Results

| Method | NDCG@10 | MRR | Recall@10 | Hit@10 | Hit@1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 mixed tokenizer | 0.1964 | 0.3319 | 0.1819 | 0.4467 | 0.2800 |
| Dense BGE-M3 | 0.4295 | 0.7034 | 0.3742 | 0.8533 | 0.6267 |
| Default Hybrid RRF | 0.3903 | 0.6564 | 0.3392 | 0.8267 | 0.5667 |
| Weighted Hybrid RRF | 0.4383 | 0.6994 | 0.3858 | 0.8600 | 0.6200 |
| Weighted Hybrid + deterministic variants/routes | 0.2665 | 0.4488 | 0.2649 | 0.7000 | 0.3600 |

## Interpretation

The best no-rerank path remains plain Weighted Hybrid RRF. Deterministic variants/routes hurt both ranking and recall at top 10:

- `NDCG@10` drops from `0.4383` to `0.2665`.
- `Recall@10` drops from `0.3858` to `0.2649`.
- `Hit@10` drops from `0.8600` to `0.7000`.

The likely cause is noisy expansion. Route templates such as `guide/tutorial/source path/title` and broad troubleshooting terms widen the candidate pool, but they also pull in generic docs that outrank the exact evidence. This matches the v2.3 finding that the bottleneck is not simply “more candidates”; it is acquiring the right candidates without adding too much route noise.

## Product Decision

Do not enable deterministic variants/routes as a product default.

The safe migration is:

1. Keep the current product default on plain hybrid retrieval, optional KG recall, doc-window context, upload boost, parent context, and timeout fallback.
2. Add deterministic variants/routes only behind explicit config flags for future diagnostics.
3. Continue improving candidate acquisition with narrower exact-match boosts over `title`, `source_path`, API symbols, and domain metadata before another reranked run.

The latest strict formal result remains v2.3 candidate-grid rerank:

| Run | NDCG@10 | Recall@10 | Hit@10 | Hit@1 |
| --- | ---: | ---: | ---: | ---: |
| v2.3 candidate-grid rerank | 0.6163 | 0.5310 | 0.9133 | 0.7800 |

This still does not support claiming `NDCG@10=0.83`, `0.86`, or higher.
