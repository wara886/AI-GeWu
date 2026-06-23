# RAG Benchmark v2.2: Parent Window + Rerank Cache

## Summary

v2.2 is a retrieval-focused experiment on top of the v2 Golden Queries. It keeps v1/v2/v2.1 formal artifacts unchanged and writes new results under `results/experiments/v2-2-parent-cache/`.

The best real retrieval result is now `weighted_hybrid_doc_window_rerank`:

| Run | Best method | NDCG@10 | Recall@10 | Hit@10 | Hit@1 |
| --- | --- | ---: | ---: | ---: | ---: |
| v2.1 | weighted_hybrid_rerank | 0.5901 | 0.5009 | 0.9333 | 0.8000 |
| v2.2 | weighted_hybrid_doc_window_rerank | 0.6120 | 0.5275 | 0.9267 | 0.7800 |

This is a real improvement, but it is not close to 0.87. The gain comes from adding same-document neighboring chunks before reranking; the small Hit@1 drop shows that the expansion also introduces ranking noise.

## Retrieval Results

| Method | NDCG@10 | Recall@10 | Hit@10 | Hit@1 |
| --- | ---: | ---: | ---: | ---: |
| Dense BGE-M3 | 0.4295 | 0.3742 | 0.8533 | 0.6267 |
| BM25 mixed tokenizer | 0.1964 | 0.1819 | 0.4467 | 0.2800 |
| Default Hybrid RRF | 0.3903 | 0.3392 | 0.8267 | 0.5667 |
| Weighted Hybrid RRF | 0.4383 | 0.3858 | 0.8600 | 0.6200 |
| Weighted Hybrid + reranker | 0.5901 | 0.5009 | 0.9333 | 0.8000 |
| Weighted Hybrid + doc window + reranker | 0.6120 | 0.5275 | 0.9267 | 0.7800 |

## Candidate Ceiling

| Candidate pool | Recall@50 | Recall@100 | Hit@100 | Oracle NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Weighted Hybrid top100 | 0.6833 | 0.7551 | 0.9667 | 0.8012 |
| Weighted Hybrid top50 + doc window | 0.6898 | 0.8047 | 0.9467 | 0.8321 |

Doc-window expansion improves candidate recall and oracle NDCG, so it is useful. It still misses the v2.2 target of `candidate_recall@100 >= 0.82`, which means the next bottleneck is candidate acquisition, not just reranking.

## Cache

The reranker score cache is stored at `data/rerank_cache/v2/bge_reranker_v2_m3.jsonl`.

| Method | Cache hits | Cache misses | Writes | Hit rate |
| --- | ---: | ---: | ---: | ---: |
| weighted_hybrid_rerank | 7,500 | 0 | 0 | 100% |
| weighted_hybrid_doc_window_rerank | 14,980 | 0 | 0 | 100% |

The read-only rerun produced identical metrics and reduced rerank stages from minutes to seconds.

## Query Rewrite

v2.2 implements status-aware rewrite caching with `ok`, `empty`, and `parse_error`, raw response storage, and `--force-rewrite-empty`. It was not rerun here because `MIMO_API_KEY` was not set in the shell.

The existing v2.1 rewrite cache still has only `10/150` non-empty rewrites, so rewrite remains unproven as a quality lever until the cache is regenerated with a working judge/model budget.

## Generation And RAGAS

v2.2 adds raw generation metadata, one retry for empty answers, and `eval_status.json` for RAGAS external failures. If the judge raises 401/402/rate-limit style errors, `generation_metrics.json` is marked `provisional: true`.

Generation was not rerun in v2.2 because no valid Mimo key was available in the current environment. The prior v2.1 `top_k=8` raw run had 11 empty answers; those metrics should remain treated cautiously because Mimo balance errors were observed during judging.

After this experiment, token guards were added for follow-up runs: `--skip-ragas` writes a non-LLM status instead of calling the judge, `--generation-limit` caps raw generation samples, `--ragas-sample-size` marks sampled RAGAS outputs as provisional, and `--query-rewrite-cache-readonly` prevents cache misses from calling Mimo during retrieval experiments.

## Current Diagnosis

The ranking layer is now better: reranking moved NDCG@10 from 0.4383 to 0.5901, and doc-window expansion moved it further to 0.6120.

The remaining gap is mostly candidate coverage. Even with doc-window expansion, candidate recall@100 is 0.8047, so the system cannot reliably reach much higher strict NDCG without finding more answer-supporting chunks before rerank.

Procedural queries remain weaker than other types after doc-window expansion: candidate recall@100 is 0.7753 and oracle NDCG@10 is 0.8051. These queries often need multi-step or cross-section evidence rather than adjacent chunks only.

## Next Improvements

1. Regenerate query rewrites with the v2.2 strict prompt once Mimo is available; accept the rewrite experiment only if at least 135 of 150 queries have non-empty rewrites.
2. Add parent-section chunks during indexing instead of expanding only adjacent leaf chunks at retrieval time.
3. Add multi-query retrieval for procedural questions: original query, English keyword rewrite, API/class-name query, and error/metric query.
4. Add a reranker input template that includes title, source path, and neighboring headings, not only raw chunk text.
5. Review low-ceiling procedural queries manually; if labels require non-adjacent chunks, add those as graded positives instead of relying on neighbor heuristics.

## Acceptance

v2.2 improves the current best strict NDCG@10 from `0.5901` to `0.6120`. It does not justify claiming `0.83`, `0.86`, or `0.87`. The public wording should be: “v2.2 weighted Hybrid + doc-window rerank reaches strict graded NDCG@10 = 0.6120 on 150 real Golden Queries.”
