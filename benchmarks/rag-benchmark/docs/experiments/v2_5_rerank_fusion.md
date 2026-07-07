# RAG Benchmark v2.5: Rerank Fusion Strategy

## Summary

v2.5 fixes the main strategy issue found after v2.4: the final rank should not
trust the cross-encoder reranker score alone. On the frozen v2 Golden Queries,
blending the BGE reranker score with the original candidate acquisition score
raises the best strict retrieval-only result:

| Run | Best method | NDCG@10 | Recall@10 | Hit@10 | Hit@1 |
| --- | --- | ---: | ---: | ---: | ---: |
| v2.3 | Weighted Hybrid + doc-window + BGE reranker | 0.6163 | 0.5310 | 0.9133 | 0.7800 |
| v2.5 | Weighted Hybrid + doc-window + BGE reranker + candidate-score fusion | 0.6420 | 0.5678 | 0.9400 | 0.7867 |

This passes the P1 target of `NDCG@10 >= 0.63` and `Recall@10 >= 0.55`, but
it still does not support claiming `NDCG@10=0.83`, `0.86`, or higher.

## What Changed

The candidate pool is unchanged:

| Parameter | Value |
| --- | --- |
| base retriever | Weighted Hybrid RRF |
| dense_weight | 1.0 |
| bm25_weight | 0.3 |
| rrf_k | 10 |
| fetch_multiplier | 5 |
| candidate mode | doc_window |
| neighbor_window | 2 |
| candidate_max_n | 200 |
| rerank_top_n | 50 |
| rerank_input_mode | raw |

The final score changes from:

```text
final = reranker_score
```

to:

```text
final = z(reranker_score) + 0.4 * z(candidate_score)
```

The candidate score is the pre-rerank score produced by the upstream retriever
after weighted RRF and doc-window candidate expansion.

## Formal Command

```bash
python scripts/05_retrieval_eval.py \
  --benchmark-version v2 \
  --results-dir results/experiments/v2-5-rerank-fusion \
  --reuse-weighted-grid \
  --reranker bge-reranker-v2-m3 \
  --rerank-top-n 50 \
  --rerank-input-mode raw \
  --rerank-score-cache data/rerank_cache/v2/bge_reranker_v2_m3.jsonl \
  --rerank-cache-readonly \
  --rerank-final-score-mode rerank_candidate_z \
  --rerank-candidate-score-weight 0.4 \
  --candidate-context-mode doc_window \
  --candidate-neighbor-window 2 \
  --candidate-max-n 200
```

The formal run used the existing local rerank score cache in readonly mode:

| Method | Requests | Hits | Misses | Writes |
| --- | ---: | ---: | ---: | ---: |
| weighted_hybrid_rerank | 7,500 | 7,500 | 0 | 0 |
| weighted_hybrid_doc_window_rerank | 26,611 | 26,611 | 0 | 0 |
| weighted_hybrid_doc_window_rerank_fused | 26,611 | 26,611 | 0 | 0 |

## Results

| Method | NDCG@10 | MRR | Recall@10 | Hit@10 | Hit@1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 mixed tokenizer | 0.1964 | 0.3319 | 0.1819 | 0.4467 | 0.2800 |
| Dense BGE-M3 | 0.4295 | 0.7034 | 0.3742 | 0.8533 | 0.6267 |
| Default Hybrid RRF | 0.3903 | 0.6564 | 0.3392 | 0.8267 | 0.5667 |
| Weighted Hybrid RRF | 0.4383 | 0.6994 | 0.3858 | 0.8600 | 0.6200 |
| Weighted Hybrid + BGE reranker | 0.5901 | 0.8442 | 0.5009 | 0.9333 | 0.8000 |
| Weighted Hybrid + fused reranker | 0.5836 | 0.8305 | 0.5108 | 0.9400 | 0.7733 |
| Weighted Hybrid + doc-window + BGE reranker | 0.6144 | 0.8313 | 0.5309 | 0.9267 | 0.7867 |
| Weighted Hybrid + doc-window + fused reranker | 0.6420 | 0.8339 | 0.5678 | 0.9400 | 0.7867 |

## Strategy Diagnosis

The missing lift in v2.4 was not mainly a data-side regression. Broad
deterministic variants/routes added generic terms like guide, tutorial, source
path, title, troubleshooting, and configuration. They widened the candidate pool
but pulled in noisy documents that outranked the exact evidence.

The v2.5 result shows a separate strategy bottleneck: after doc-window expansion,
the correct chunks are often already in the candidate pool, but pure reranker
sorting can push them below noisy neighboring chunks. Keeping some candidate
acquisition signal corrects this. The original retriever carries useful document,
path, and dense/BM25 agreement information that the cross-encoder score alone
does not preserve.

Metadata boost also helped only before reranking:

| Method | NDCG@10 | Recall@10 | Decision |
| --- | ---: | ---: | --- |
| Weighted Hybrid no-rerank | 0.4383 | 0.3858 | baseline |
| Weighted Hybrid + metadata boost no-rerank | 0.4439 | 0.4050 | small candidate gain |
| Weighted Hybrid + metadata boost + reranker | 0.5948 | 0.5066 | below doc-window best |

The conclusion is: candidate metadata is useful, but only with strict gating.
It should not be enabled as the default strategy yet.

## Remaining Bottleneck

v2.3 ceiling analysis still matters. The doc-window candidate pool can reach
oracle `NDCG@10=0.8321`, while the real v2.5 fused rank reaches `0.6420`.
That gap means two problems remain:

1. Ranking is still imperfect even when the evidence is in the candidate pool.
2. Some low-ceiling queries still miss the exact gold chunks before reranking.

The weak buckets remain procedural queries, document-origin queries, and Chinese
queries whose relevant chunks are English technical documentation. Some strict
metrics also penalize same-document neighboring chunks even when they are useful
for answering, so label review and parent-section chunking still matter.

## Product Decision

Safe to migrate later:

1. Keep doc-window candidate acquisition.
2. Add final-score fusion behind config, defaulting to a conservative weight.
3. Keep broad deterministic routes disabled by default.
4. Keep metadata boost as an experimental path until stricter generic-token
   gating is proven.

Do not migrate routes or metadata boost as a default product behavior based on
the current results.

## Next Work

The next benchmark-first steps are:

1. Add candidate-fusion evaluation to the candidate grid so weight/window/top-n
   tuning is formal, not a side scan.
2. Review low-ceiling queries where candidate recall is still zero or below 0.5.
3. Rebuild heading-aware parent chunks and rerank with parent/section context.
4. Add strict symbol/path/entity recall for API names and config keys.
5. Only after retrieval improves again, rerun generation and RAGAS.
