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

The table above is the frozen formal v1/v2 baseline. Later experiments reuse the v2 query set
and write artifacts under `results/experiments/`; they are retrieval-only unless explicitly noted.

## Retrieval Experiments

| Experiment | Best method | NDCG@10 | Recall@10 | Hit@10 | Hit@1 | Scope |
|---|---|---:|---:|---:|---:|---|
| v2.1 | Weighted Hybrid + BGE reranker | 0.5901 | 0.5009 | 0.9333 | 0.8000 | Retrieval-only; generation/RAGAS run was provisional. |
| v2.2 | Weighted Hybrid + doc-window + BGE reranker | 0.6120 | 0.5275 | 0.9267 | 0.7800 | Retrieval-only; generation not rerun. |
| v2.3 | Candidate grid best: Weighted Hybrid + doc-window + BGE reranker | 0.6163 | 0.5310 | 0.9133 | 0.7800 | Retrieval-only; generation/RAGAS not rerun. |
| v2.4 | Plain Weighted Hybrid in deterministic-routes no-rerank check | 0.4383 | 0.3858 | 0.8600 | 0.6200 | No-rerank diagnostic; deterministic variants/routes path dropped to NDCG@10=0.2665. |
| v2.5 | Weighted Hybrid + doc-window + BGE reranker + candidate-score fusion | 0.6420 | 0.5678 | 0.9400 | 0.7867 | Retrieval-only; first strong fusion result. |
| v2.14 | Metadata grid + group-aware candidate fusion | 0.6886 | 0.6149 | 0.9267 | 0.8133 | Retrieval-only; added metadata/doc grouping. |
| v2.16 | Metadata symbol boost + group-aware fusion | 0.7064 | 0.6356 | 0.9667 | 0.8267 | Retrieval-only; stronger API/symbol matching. |
| v2.18 | Exact symbol boost strengthened | 0.7123 | 0.6401 | 0.9733 | 0.8333 | Retrieval-only; exact symbol cases improved. |
| v2.19 | Metadata final-score fusion | 0.7246 | 0.6480 | 0.9800 | 0.8600 | Retrieval-only; current best strict aggregate result. |

The latest best strict retrieval-only result is `v2.19 NDCG@10=0.7246`. v2.4 is a
diagnostic negative result for broad deterministic routes, not a new best run. The improvement
from v2.5 to v2.19 comes from fusing reranker score, original candidate score, doc-level group
score, and metadata/symbol score. These results do not support claiming aggregate
`NDCG@10=0.76`, `0.83`, `0.86`, or `0.87`.

### Metric Reading

| Metric | What it tests | Current v2.19 interpretation |
|---|---|---|
| Hit@10 | Whether top 10 contains at least one relevant chunk. | 0.9800 means almost every query finds at least one relevant chunk. |
| Recall@10 | How many of all graded relevant chunks appear in top 10. | 0.6480 means evidence coverage is materially better but still incomplete for multi-evidence questions. |
| NDCG@10 | Whether highly relevant chunks are ranked early in top 10. | 0.7246 is the current best strict ranking result. |
| Oracle NDCG@10 | Best possible top-10 order if candidate chunks were perfectly reranked. | v2.5 doc-window candidate pool reached oracle 0.8321, so v2.19 still has room in ranking and candidate acquisition. |

The current bottleneck is candidate acquisition rather than basic hit rate. Candidate-grid
expansion slightly improves strict NDCG, but low-ceiling review still shows missing evidence for
procedural, document-origin, and English-document queries. v2.4 shows that broad deterministic
query variants/routes are noisy and should remain opt-in. v2.19 shows that pure reranker sorting
still benefits from upstream candidate, doc-group, and metadata/symbol signals. The next retrieval
work should target better heading-aware indexing, graph/path-aware recall, and low-ceiling label
review.

### About the 0.76 Number

`0.76` appears in older artifacts, but not as a final strict aggregate `NDCG@10` result. The
closest matches are older document-level metrics such as `doc_hit_rate@5=0.76` /
`doc_recall@5=0.76`, v2 candidate-ceiling metrics such as `candidate_recall@100=0.7551`, and
group-level candidate recall such as document-origin queries at `0.7674`. Those are useful
diagnostics, but they should not be presented as overall chunk-level `NDCG@10`.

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
`0.87`. The reproducible v1 result is `BGE-M3 Dense NDCG@10=0.4045`; the frozen v2
formal result is `Weighted Hybrid RRF NDCG@10=0.4338`; the latest retrieval-only
best experiment is `v2.19 metadata final-score fusion NDCG@10=0.7246`. The v2.4 deterministic routes check
did not improve the best result. Older `0.76`-level numbers refer to document-level hit/recall,
candidate recall, group-level recall, oracle-related ceilings, or individual query scores, not
the final aggregate strict chunk-level NDCG@10.

The v2 increase comes from two changes: broader query coverage and multi-chunk graded labels.
The retrieval problem is still difficult because most official documents are English while
many queries are Chinese. BM25 is lexical, so it helps only when the query contains shared
technical terms; weighted RRF works by downweighting BM25 noise rather than treating it as
equal to Dense.

Next optimization paths include narrower query translation/keyword expansion, parent-section
indexing, graph/path-aware recall, and a focused human review pass over low-ceiling v2 queries.
