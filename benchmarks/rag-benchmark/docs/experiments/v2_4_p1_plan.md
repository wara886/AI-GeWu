# RAG Benchmark v2.4 P1 Plan

## Baseline

The current latest retrieval-only result is v2.3:

| Method | NDCG@10 | Recall@10 | Hit@10 | Hit@1 |
| --- | ---: | ---: | ---: | ---: |
| Candidate grid best | 0.6163 | 0.5310 | 0.9133 | 0.7800 |

Best v2.3 configuration:

| Parameter | Value |
| --- | --- |
| base retriever | Weighted Hybrid RRF |
| dense_weight | 1.0 |
| bm25_weight | 0.3 |
| rrf_k | 10 |
| fetch_multiplier | 5 |
| neighbor_window | 3 |
| candidate_max_n | 200 |
| rerank_top_n | 50 |
| rerank_input_mode | raw |

This is still far from `NDCG@10=0.86`. The blocker is not basic hit rate: `Hit@10`
is already 0.9133. The blocker is evidence coverage and candidate acquisition.

## Low-Ceiling Review

Source file:

`results/experiments/v2-3-candidate-acquisition/low_ceiling_review.csv`

Distribution across the 30 lowest-ceiling queries:

| Field | Distribution |
| --- | --- |
| query_type | procedural 12, comparative 7, factual 6, troubleshooting 5 |
| query_origin | document 19, scenario 11 |
| relevant_language_bucket | en 24, mixed 5, zh 1 |
| average relevant chunks/query | 5.50 |
| average candidate_recall@100 | 0.3424 |
| average oracle_ndcg@10 | 0.3599 |
| zero candidate recall queries | 8 |
| candidate_recall@100 < 0.5 | 18 |

Interpretation:

- Many failures are complete candidate misses, not reranker mistakes.
- The weakest bucket is Chinese queries over English technical documents.
- Procedural and troubleshooting queries often require exact API/class/config
  names or non-adjacent evidence sections.
- Document-origin queries are overrepresented, which suggests chunk boundaries,
  headings, and source-path/title matching are not strong enough.

## Typical Failure Modes

| Failure mode | Example | Required fix |
| --- | --- | --- |
| Cross-lingual lexical miss | Chinese query asks for English API docs. | Generate English keyword/query variants before retrieval. |
| API/class-name miss | Query implies a function but does not include its exact symbol. | Extract and search symbols from titles, paths, and likely API terms. |
| Section boundary miss | Evidence is split across nearby or parent sections. | Build heading-aware parent sections during indexing. |
| Procedural multi-evidence miss | Steps are in different chunks or headings. | Use procedural multi-search routes and parent context. |
| Domain confusion | Similar generic docs outrank exact source docs. | Boost title/source_path/domain matches and rerank with metadata context. |

## P1 Execution Order

1. Candidate acquisition:
   - deterministic query variants;
   - cached query rewrite/translation when available;
   - exact symbol/title/source-path keyword routes.
2. Heading-aware parent sections:
   - parse Markdown headings;
   - preserve section title path;
   - attach child chunks to section-level parent content.
3. Procedural/troubleshooting retrieval route:
   - original Chinese query;
   - English technical query;
   - API/config/symbol query;
   - title/source-path query.
4. v2.4 retrieval evaluation:
   - write results under `results/experiments/v2-4-p1-retrieval/`;
   - compare against v2.3 using strict NDCG@10, Recall@10, Hit@10, and
     candidate_recall@100.
5. Product RAG migration:
   - only migrate strategies that improve benchmark or clearly improve low-ceiling
     query traces.

## Acceptance

Do not claim `NDCG@10=0.86` unless a strict reproducible run reaches it.

P1 should be considered useful if it improves at least one of:

| Metric | v2.3 | P1 target |
| --- | ---: | ---: |
| NDCG@10 | 0.6163 | >= 0.63 |
| Recall@10 | 0.5310 | >= 0.55 |
| candidate_recall@100 | 0.7533 best strict run / 0.8047 best ceiling run | > 0.82 |
| zero-recall low-ceiling queries | 8 of 30 | <= 4 of 30 |

