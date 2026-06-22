# Benchmark Data

## Formal v1 inputs

- `sources.yaml`: source registry, quotas, licenses, paths, and language policy.
- `sources.lock.yaml`: immutable Git commit for every source.
- `corpus/documents.jsonl`: 1,500 normalized document units.
- `chunks/chunks.jsonl`: 18,307 provenance-preserving chunks.
- `golden_queries/queries.jsonl`: 50 LLM-assisted golden queries generated from
  real official chunks, with 10 stratified reviewed rows imported for v1 release.

Every formal document records:

`doc_id/title/text/source/source_url/repo_url/source_path/commit_sha/`
`license_spdx/language/domain/content_sha256/collected_at/corpus_type`.

## Synthetic baseline

`fixtures/smoke/` contains the previous generated corpus and query fixtures.
`results/synthetic_baseline/` contains its historical metrics. They are explicitly
excluded from formal validation and must not be quoted as real benchmark results.

## Formal v1 results

- Retrieval: BM25(mixed) NDCG@10=0.1936, BGE-M3 Dense NDCG@10=0.4045,
  equal-weight Hybrid RRF NDCG@10=0.3407, weighted Hybrid RRF best
  NDCG@10=0.4019.
- Generation/RAGAS with Xiaomi Mimo judge and the selected Dense retriever:
  faithfulness=0.6651, context_precision=0.5700, context_recall=0.4833.
- `answer_relevancy` is not reported in this run because the Mimo endpoint does
  not support the `n` parameter used by RAGAS for that metric.

## Reproducibility

The collector reads only the paths declared in `sources.yaml`, checks out the
commit in `sources.lock.yaml`, removes exact duplicates, rejects SimHash similarity
of 0.90 or higher within a language, and writes records in stable ID order.

Refreshing upstream versions is an explicit operation:

```bash
.venv/bin/python scripts/01_collect_official.py --refresh-lock
```
