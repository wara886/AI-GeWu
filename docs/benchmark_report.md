# Benchmark Report

## Formal Scope

- Documents: 1,500 official/open-source technical documents.
- Chunks: 18,307 provenance-preserving chunks.
- v1 queries: 50 LLM-assisted Golden Queries, 10 reviewed rows.
- v2 queries: 150 LLM-assisted Golden Queries, 49 Codex-assisted reviewed rows.
- Embedding: BGE-M3 for multilingual dense retrieval.
- Judge: Xiaomi Mimo OpenAI-compatible API for generation/RAGAS stages.

## Retrieval Results

| Method | v1 NDCG@10 | v2 NDCG@10 | Notes |
|---|---:|---:|---|
| BM25(mixed tokenizer) | 0.1936 | 0.1964 | Still weak for Chinese queries over mostly English docs. |
| BGE-M3 Dense | 0.4045 | 0.4295 | Strong multilingual semantic baseline. |
| Equal Hybrid RRF | 0.3407 | 0.3903 | BM25 noise can still push Dense hits down. |
| Weighted Hybrid RRF best | 0.4019 | 0.4338 | v2 best params: dense_weight=1.0, bm25_weight=0.3, rrf_k=20, fetch_multiplier=5. |

## Golden Queries v2

v2 is implemented as a parallel benchmark path and does not overwrite v1. It expands the
evaluation set to 150 queries and uses multi-chunk graded relevance labels.

| Item | v1 | v2 |
|---|---:|---:|
| Query count | 50 | 150 |
| Reviewed rows | 10 | 49 Codex-assisted |
| Relevant chunks per query | 1.00 avg | 7.95 avg |
| Query file | `data/golden_queries/queries.jsonl` | `data/golden_queries/v2/queries.jsonl` |
| Results directory | `results/` | `results/v2/` |
| Release manifest | `data/releases/v1/manifest.json` | `data/releases/v2/manifest.json` |

The v2 review import was completed with Codex-assisted consistency review by explicit user
authorization. It is useful for release gating and reproducibility, but an external human
spot-check is still recommended before using the numbers in a resume or public write-up.

## Generation Results

Generation is evaluated with each benchmark version's selected retriever:

| Metric | v1 Dense | v2 weighted Hybrid |
|---|---:|---:|
| faithfulness | 0.6651 | 0.6439 |
| context_precision | 0.5700 | 0.5172 |
| context_recall | 0.4833 | 0.3684 |

`answer_relevancy` is not reported in this run because the current Mimo endpoint does not support the `n` parameter required by that RAGAS metric.

## Interpretation

The current strict exact/graded chunk metric should not be presented as `NDCG@10=0.86` or
`0.87`. The reproducible v1 result is `BGE-M3 Dense NDCG@10=0.4045`; the latest v2
result is `Weighted Hybrid RRF NDCG@10=0.4338`.

The v2 increase comes from two changes: broader query coverage and multi-chunk graded labels.
The retrieval problem is still difficult because most official documents are English while
many queries are Chinese. BM25 is lexical, so it helps only when the query contains shared
technical terms; weighted RRF works by downweighting BM25 noise rather than treating it as
equal to Dense.

Next optimization paths include multilingual reranking, query translation/keyword expansion,
parent-child retrieval, graph/path-aware recall, and a true human review pass over v2.
