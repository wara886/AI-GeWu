# Benchmark Report

## Formal v1 Scope

- Documents: 1,500 official/open-source technical documents.
- Chunks: 18,307 provenance-preserving chunks.
- Queries: 50 LLM-assisted Golden Queries.
- Review: 10 stratified reviewed rows.
- Embedding: BGE-M3 for multilingual dense retrieval.
- Judge: Xiaomi Mimo OpenAI-compatible API for generation/RAGAS stages.

## Retrieval Results

| Method | NDCG@10 | Notes |
|---|---:|---|
| BM25(mixed tokenizer) | 0.1936 | Better technical token handling than pure jieba, but still weak for Chinese queries over English docs. |
| BGE-M3 Dense | 0.4045 | Current best formal retrieval result. |
| Equal Hybrid RRF | 0.3407 | BM25 noise can push Dense hits out of top10. |
| Weighted Hybrid RRF best | 0.4019 | Best params: dense_weight=1.0, bm25_weight=0.1, rrf_k=20, fetch_multiplier=5. |

## Golden Queries v2

v2 is implemented as a parallel benchmark path and does not overwrite v1. The 150-query draft has been generated; review and evaluation are still pending.

| Item | v1 | v2 |
|---|---:|---:|
| Query count | 50 | 150 draft queries generated |
| Required reviewed rows | 10 | 49 exported review rows pending |
| Relevant chunks per query | 1.0 avg in current data | 7.95 avg in draft data |
| Query file | `data/golden_queries/queries.jsonl` | `data/golden_queries/v2/queries.jsonl` |
| Results directory | `results/` | `results/v2/` |
| Release manifest | `data/releases/v1/manifest.json` | `data/releases/v2/manifest.json` |

v2 metrics are not reported until the exported review rows have been reviewed/imported and retrieval/generation evaluation has been rerun. Until then, v1 remains the only formal result.

## Generation Results

Generation is evaluated with the selected Dense retriever:

| Metric | Score |
|---|---:|
| faithfulness | 0.6651 |
| context_precision | 0.5700 |
| context_recall | 0.4833 |

`answer_relevancy` is not reported in this run because the current Mimo endpoint does not support the `n` parameter required by that RAGAS metric.

## Interpretation

The current strict exact-chunk metric should not be presented as `NDCG@10=0.86`. The reproducible v1 result is `BGE-M3 Dense NDCG@10=0.4045`.

The main reason Hybrid does not beat Dense is the cross-language setup: most official documents are English, while the Golden Queries are Chinese. BM25 is based on lexical overlap and cannot bridge languages as effectively as BGE-M3. Weighted RRF nearly matches Dense after downweighting BM25, but it does not surpass Dense yet.

Next optimization paths include multilingual reranking, query translation/keyword expansion, parent-child retrieval, and Golden Query v2 with multiple supporting chunks per query.
