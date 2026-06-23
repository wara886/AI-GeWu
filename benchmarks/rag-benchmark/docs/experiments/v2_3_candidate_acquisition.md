# RAG Benchmark v2.3: Candidate Acquisition Grid

## Summary

v2.3 is a retrieval-focused experiment on top of the frozen v2 Golden Queries. It keeps v1/v2/v2.1/v2.2 artifacts unchanged and writes new results under `results/experiments/v2-3-candidate-acquisition/`.

The best strict retrieval result is now `candidate_grid_best`:

| Run | Best method | NDCG@10 | Recall@10 | Hit@10 | Hit@1 |
| --- | --- | ---: | ---: | ---: | ---: |
| v2.2 | weighted_hybrid_doc_window_rerank | 0.6120 | 0.5275 | 0.9267 | 0.7800 |
| v2.3 | candidate_grid_best | 0.6163 | 0.5310 | 0.9133 | 0.7800 |

This is a real but small improvement. It does not support claiming `0.83`, `0.86`, or `0.87`. The main finding is that simply widening neighboring chunks and candidate limits does not reliably lift the candidate ceiling.

## Retrieval Results

| Method | NDCG@10 | Recall@10 | Hit@10 | Hit@1 |
| --- | ---: | ---: | ---: | ---: |
| Dense BGE-M3 | 0.4295 | 0.3742 | 0.8533 | 0.6267 |
| BM25 mixed tokenizer | 0.1964 | 0.1819 | 0.4467 | 0.2800 |
| Default Hybrid RRF | 0.3903 | 0.3392 | 0.8267 | 0.5667 |
| Weighted Hybrid RRF | 0.4383 | 0.3858 | 0.8600 | 0.6200 |
| Weighted Hybrid + reranker | 0.5901 | 0.5009 | 0.9333 | 0.8000 |
| Candidate grid best | 0.6163 | 0.5310 | 0.9133 | 0.7800 |

Best candidate-grid configuration:

| Parameter | Value |
| --- | --- |
| neighbor_window | 3 |
| candidate_max_n | 200 |
| rerank_top_n | 50 |
| rerank_input_mode | raw |

## Candidate Grid

Top configurations by strict NDCG@10:

| neighbor_window | candidate_max_n | rerank_top_n | NDCG@10 | Recall@10 | Hit@1 | Candidate Recall@100 | Oracle NDCG@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 200 | 50 | 0.6163 | 0.5310 | 0.7800 | 0.7533 | 0.7984 |
| 3 | 200 | 100 | 0.6158 | 0.5301 | 0.7800 | 0.7533 | 0.7984 |
| 2 | 150 | 50 | 0.6156 | 0.5338 | 0.7800 | 0.7995 | 0.8279 |
| 3 | 200 | 75 | 0.6154 | 0.5290 | 0.7800 | 0.7533 | 0.7984 |
| 2 | 150 | 75 | 0.6151 | 0.5325 | 0.7800 | 0.7975 | 0.8273 |

Top configurations by candidate recall:

| neighbor_window | candidate_max_n | rerank_top_n | NDCG@10 | Candidate Recall@100 | Oracle NDCG@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100 | 50 | 0.6120 | 0.8047 | 0.8321 |
| 1 | 150 | 50 | 0.6082 | 0.8047 | 0.8321 |
| 1 | 200 | 50 | 0.6082 | 0.8047 | 0.8321 |
| 1 | 100 | 100 | 0.6112 | 0.8043 | 0.8325 |
| 1 | 150 | 100 | 0.6080 | 0.8043 | 0.8325 |

Interpretation: the best NDCG configuration is not the best candidate-ceiling configuration. Larger windows can help a few top-10 rankings, but they also add noisy neighbors and can reduce candidate recall after truncation. The v2.3 target of `candidate_recall@100 >= 0.85` was not reached.

## Ceiling Diagnosis

The weighted-hybrid top100 ceiling remains:

| Candidate pool | Recall@50 | Recall@100 | Hit@100 | Oracle NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Weighted Hybrid top100 | 0.6833 | 0.7551 | 0.9667 | 0.8012 |
| Weighted Hybrid top50 + doc window | 0.6898 | 0.8047 | 0.9467 | 0.8321 |

Doc-window ceiling by group:

| Group | Candidate Recall@100 | Oracle NDCG@10 |
| --- | ---: | ---: |
| factual | 0.8315 | 0.8588 |
| procedural | 0.7753 | 0.8051 |
| comparative | 0.8080 | 0.8408 |
| troubleshooting | 0.8088 | 0.8288 |
| document-origin queries | 0.7674 | 0.8019 |
| scenario-origin queries | 0.8419 | 0.8622 |
| English relevant chunks | 0.7836 | 0.7969 |
| Chinese relevant chunks | 0.9317 | 0.9691 |

The weakest areas are still procedural, document-origin, and English-document queries. This matches the earlier diagnosis: many queries are Chinese while most answer chunks are English technical docs, and procedural questions often need non-adjacent sections or API examples.

## Low-Ceiling Review

The low-ceiling review file is:

`results/experiments/v2-3-candidate-acquisition/low_ceiling_review.csv`

It contains the 30 lowest ceiling queries, their missing relevant chunks, and current top20 candidates. Among these 30 queries:

| Field | Distribution |
| --- | --- |
| query_type | factual 6, procedural 12, comparative 7, troubleshooting 5 |
| query_origin | document 19, scenario 11 |
| relevant_language_bucket | en 24, mixed 5, zh 1 |
| average candidate_recall@100 | 0.3424 |

This file should drive the next manual review pass. The goal is to decide whether failures are caused by true candidate misses, overly strict labels, or chunk boundaries that split answer evidence across non-adjacent sections.

## Cache And Cost

The reranker score cache is stored at `data/rerank_cache/v2/bge_reranker_v2_m3.jsonl`.

Best v2.3 run cache stats:

| Requests | Hits | Misses | Writes |
| ---: | ---: | ---: | ---: |
| 29,586 | 28,019 | 1,567 | 1,567 |

This experiment used local retrieval, local embeddings/indexes, and local BGE reranker scoring. It did not call Mimo. Query rewrite, raw generation, and RAGAS were intentionally not run by default because they consume external API tokens.

## Generation And RAGAS

Generation/RAGAS is not a formal v2.3 result yet. The safe next sequence is:

```bash
python scripts/06_generation_eval.py \
  --benchmark-version v2 \
  --results-dir results/experiments/v2-3-candidate-acquisition \
  --generation-limit 10 \
  --skip-ragas
```

Only after this smoke run has no empty-answer issues should a sampled RAGAS run be triggered:

```bash
python scripts/06_generation_eval.py \
  --benchmark-version v2 \
  --results-dir results/experiments/v2-3-candidate-acquisition \
  --ragas-only \
  --raw-input results/experiments/v2-3-candidate-acquisition/generation_raw.json \
  --ragas-sample-size 20 \
  --ragas-max-workers 2
```

Both commands call Mimo unless the raw file already exists, so they should be treated as explicit paid runs.

## Conclusions

v2.3 improves strict NDCG@10 from `0.6120` to `0.6163`, but it does not reach the `0.65` target. The best path is not broader adjacent expansion; the next meaningful improvements should target candidate acquisition before rerank:

1. Rebuild the query rewrite cache with a strict non-empty policy, then use it read-only in retrieval.
2. Add parent-section or heading-aware chunks during indexing instead of adding only neighboring leaf chunks at retrieval time.
3. Add procedural-query multi-search routes: original Chinese query, English keyword query, API/class-name query, and error/metric query.
4. Run a focused manual review of `low_ceiling_review.csv` before changing labels or claiming higher numbers.
5. Evaluate `metadata_context` rerank input as a separate experiment; keep output chunk IDs unchanged so strict metrics remain comparable.

Public wording should be: “v2.3 candidate-grid rerank reaches strict graded NDCG@10 = 0.6163 on 150 real Golden Queries; candidate ceiling remains the bottleneck.”
