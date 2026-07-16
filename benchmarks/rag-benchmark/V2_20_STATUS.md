# RAG Benchmark v2.20 Status

> Updated: 2026-07-16
> Status: Qrel frozen; validation complete; final test sealed

## Frozen Qrel

- Queries: 150 unique QIDs.
- Review result: 41 exact-consensus rows and 109 adjudicated rows.
- Full-text retry: 4 adjudicated rows resolved before freeze.
- Review status: `frozen`.
- Final Qrel SHA-256: `212e5fb69d8ebdb1f7c98b8b1e8db01e7da55fd9c8e46ddb64079b9c3dfb453c`.
- Final queries SHA-256: `078465bb5dc040fbffdefbcc3fcd4767dea1cd4a2fb0feb38e7a9bed06b9559e`.

Authoritative files:

- `data/golden_queries/v2_20/manifest.json`
- `data/golden_queries/v2_20/queries.jsonl`
- `data/golden_queries/v2_20/final_qrel.json`
- `results/review/v2_20/final_adjudication/freeze_report.json`

`results/review/v2_20/final_adjudication/validation_report.json` is the pre-retry
intermediate validation report. Its four `needs_full_text` rows were resolved by
the full-text retry and incorporated into the frozen files. Use `freeze_report.json`
and `manifest.json` for the final state.

## Strict Validation

Only the 30-query validation split was evaluated against the frozen Qrel.

| Method | NDCG@10 | Recall@10 | Hit@10 |
| --- | ---: | ---: | ---: |
| Learned ranker | 0.7567 | 0.7798 | 0.9333 |
| Listwise | 0.7927 | 0.8417 | 0.9667 |
| 200-candidate source listwise | 0.7843 | 0.7850 | 0.9667 |
| Candidate oracle | 0.9290 | - | - |

The best measured validation score is `NDCG@10=0.7927`. It is below the 0.8
target by 0.0073. The candidate oracle shows that ranking and candidate coverage
still have headroom, but further tuning must remain validation-only.

Validation artifacts:

- `results/experiments/v2-20-learned-ranking/validation-frozen-qrel.json`
- `results/experiments/v2-20-learned-ranking/validation-frozen-qrel-listwise.json`
- `results/experiments/v2-20-learned-ranking/validation-source-frozen-qrel-listwise.json`

## Sealed Final Test

- The final 30-query split was not evaluated during this closeout.
- No final metrics were emitted.
- Do not inspect, tune on, or repeatedly run the final split.
- Run it once only after the ranking policy and release candidate are frozen.

## Verification

The Benchmark-local Python 3.12 environment passed:

```text
112 passed, 1 warning
```

The warning is the existing `jieba` dependency notice for deprecated
`pkg_resources`; it does not affect test results.
