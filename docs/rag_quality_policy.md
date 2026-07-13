# RAG Quality Policy

AGI-Saber uses three separate quality layers. A number from one layer must not
be presented as evidence for another layer.

## Layer 1: Frozen Retrieval Benchmark

- Dataset: 1,500 documents, 18,307 chunks, 150 v2 queries.
- Current best: v2.19 metadata final-score fusion.
- Scope: strict chunk-level retrieval-only.
- Metrics: `NDCG@10=0.7246`, `Recall@10=0.6480`, `Hit@10=0.9800`.
- Gate: `scripts/verify_release_baseline.py` must match the tracked artifact.

## Layer 2: Direct RAG And Answer Gate

This layer calls `/api/rag/query` and checks whether evidence is answerable:

- Answerable technical queries must be allowed with relevant evidence.
- Out-of-scope queries must be blocked by the RAG gate.
- Mixed queries must be `partial` or `block`, rather than inventing evidence.

Run:

```bash
cd apps/python-agent
.venv/bin/python scripts/eval_user_experience_rag.py \
  --base-url http://127.0.0.1:8080 \
  --retrieve-only --fast-retrieve
```

This direct RAG result is not the final client behavior.

## Layer 3: Product Answer Behavior

The client calls `/api/chat`:

- RAG evidence found: answer from knowledge with visible sources.
- RAG evidence missing: use the general model instead of refusing ordinary questions.
- Unambiguous real-time/action request: use time, weather, web, or sandbox tool even if the RAG toggle is enabled.
- Mixed knowledge and real-time requests: do not let one direct tool silently discard the other topic.

Layer 3 is enforced by `scripts/release_acceptance.py` and the release gate.

## Release Rule

A release is green only when all three layers pass. Benchmark improvement alone
does not prove answer quality, and a fluent client answer does not prove that its
knowledge evidence was retrieved correctly.
