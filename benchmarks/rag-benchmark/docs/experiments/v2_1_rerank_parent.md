# RAG Benchmark v2.1 Rerank + Parent Context Experiment

## Scope

This is an experiment report, not a replacement for the frozen v1/v2 release
metrics. Artifacts are written under:

- `results/experiments/v2-rerank-parent/`
- `data/query_rewrites/v2/mimo_rewrites.jsonl`

The experiment reuses the v2 query set and the formal corpus of 1,500 real
technical documents / 18,307 chunks.

## Retrieval Results

| Method | NDCG@10 | Recall@10 | Hit@10 | Doc Hit@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.1964 | 0.1819 | 0.4467 | 0.4600 |
| Dense BGE-M3 | 0.4295 | 0.3742 | 0.8533 | 0.8800 |
| Default Hybrid RRF | 0.3903 | 0.3392 | 0.8267 | 0.8467 |
| Weighted Hybrid RRF | 0.4383 | 0.3858 | 0.8600 | 0.8800 |
| Weighted Hybrid + BGE reranker | 0.5901 | 0.5009 | 0.9333 | 0.9467 |
| Weighted Hybrid + query rewrite | 0.4424 | 0.3872 | 0.8600 | 0.8800 |
| Weighted Hybrid + query rewrite + reranker | 0.5869 | 0.5010 | 0.9333 | 0.9467 |

Best retrieval method is `bge-weighted_hybrid_rerank` with NDCG@10 = 0.5901.

## Candidate Ceiling

Weighted Hybrid candidate-pool ceiling:

| Diagnostic | Value |
| --- | ---: |
| candidate_hit@50 | 0.9467 |
| candidate_hit@100 | 0.9667 |
| candidate_doc_hit@50 | 0.9600 |
| candidate_doc_hit@100 | 0.9800 |
| candidate_recall@50 | 0.6833 |
| candidate_recall@100 | 0.7551 |
| oracle_ndcg@10 | 0.8012 |

Interpretation: reranking fixes a large ranking problem, but the candidate pool
still does not cover all graded relevant chunks. The next ceiling is candidate
recall, not only top-10 ordering.

## Query Rewrite Finding

The Mimo rewrite cache contains 150 rows, but only 10 rows have non-empty
`rewrites`; 140 rows are empty. The v2 query file itself has 150 unique query
texts, so the low rewrite coverage is not caused by duplicated queries.

Observed effect:

- Query rewrite slightly improves non-reranked Weighted Hybrid: 0.4383 -> 0.4424.
- Query rewrite does not improve the reranked best path: 0.5901 -> 0.5869.

Conclusion: current query rewrite is not a reliable improvement yet. It needs a
stricter prompt/parser, raw-response logging, and a non-empty rewrite validation
policy before being used as a formal result.

## Generation Top-K 8

Generated 150 raw RAG answers with:

- retriever: `weighted_hybrid_rerank`
- `rag_top_k=8`
- context mode: `topk`

Raw output:

- `results/experiments/v2-rerank-parent/generation_topk8/generation_raw.json`
- rows: 150
- average contexts per row: 8.0
- empty answers: 11

RAGAS aggregate output:

| Metric | Score |
| --- | ---: |
| faithfulness | 0.8635 |
| context_precision | 0.8583 |
| context_recall | 0.6944 |

Caveat: during RAGAS evaluation the external Mimo judge returned many
`402 insufficient_balance` errors. RAGAS still emitted aggregate metrics, but
the report should treat these generation scores as provisional until rerun from
the saved raw file after account balance is restored.

Rerun command:

```bash
python scripts/06_generation_eval.py \
  --benchmark-version v2 \
  --results-dir results/experiments/v2-rerank-parent/generation_topk8 \
  --retriever-mode auto \
  --ragas-only \
  --raw-input results/experiments/v2-rerank-parent/generation_topk8/generation_raw.json \
  --ragas-max-workers 8 \
  --rag-top-k 8
```

## Conclusions

The v2.1 experiment improves strict retrieval NDCG@10 from the v2 weighted range
around 0.4338 to 0.5901 by adding a local BGE reranker. This is a real
improvement, but it is still not 0.87.

The remaining gap is explainable:

- candidate recall@50 is 0.6833, so the reranker cannot rank chunks that never
  entered the candidate pool;
- each query has multiple relevant chunks, and generation benefits from a larger
  context budget than the old `top_k=3`;
- query rewrite is currently under-covered because most cached rewrites are
  empty;
- cross-encoder reranking is accurate but expensive and should be cached or used
  selectively in production.

## Next Steps

1. Fix query rewrite generation: store raw model responses, require non-empty
   rewrites, and retry with a stricter English-keyword prompt.
2. Add a reranker score cache keyed by `(query_hash, chunk_id, model)` to avoid
   recomputing top50 scores across experiments.
3. Add parent/child retrieval: retrieve chunks, then expand to parent section or
   adjacent window before generation.
4. Run the remaining generation variants after judge balance is available:
   `top_k=5` and `doc_window(max_context_chars=12000)`.
5. Keep reporting strict exact/graded NDCG@10. Do not claim 0.83/0.87 unless a
   reproducible strict evaluation reaches it.
