# AI-Saber Agent Evaluation

This directory introduces a local, versioned Agent evaluation layer. It is
deliberately separate from the mature RAG benchmark: retrieval quality is one
subsystem score, while an Agent evaluation must also inspect intent planning,
tool use, state transitions, side effects, recovery, safety, latency, tokens,
and delivered artifacts.

## Evaluation object model

- **Suite**: a frozen, versioned collection of tasks with domain, difficulty,
  capability tags, data provenance, and split metadata.
- **Task**: the minimal evaluation unit: instruction, context/environment,
  initial state, allowed tools, expected outcome, rubric, and safety policy.
- **Trial**: one execution of `(Task, Agent version, environment version,
  seed/config)`. Non-deterministic tasks need multiple trials.
- **Trajectory**: the auditable event stream: routing decision, plan/DAG,
  model/tool/retrieval spans, arguments, observations, state changes, retries,
  errors, confirmations, tokens, cost, and wall time. Private chain-of-thought is
  not required; structured decisions and observable actions are.
- **Harness**: creates an isolated environment, injects task state, controls
  timeouts/retries, captures the trajectory, and preserves artifacts.
- **Grader**: deterministic code/state checks first, calibrated model grading
  only for semantic qualities, and human adjudication for gold data or disputes.
- **Score**: normalized primary score plus subscores, confidence, cost, and a
  root-cause category. Safety-critical violations can veto the aggregate score.

## Required evaluation flow

1. Freeze task, environment, tool schema, Agent/prompt/model version, and seed.
2. Initialize a clean Trial and record the precondition snapshot.
3. Execute through the same production entry point; capture a structured
   trajectory for every router, model, retrieval, tool, retry, and artifact span.
4. Verify final external state and artifact readability before judging prose.
5. Run code/state graders, then calibrated model graders, then human review for
   disagreements or ambiguous cases.
6. Aggregate repeated trials with mean, range/confidence interval, `pass@k` for
   exploration and `pass^k` for consistency.
7. Publish total score, capability subscores, failure taxonomy, latency, token,
   cost, and regression delta. Failed production traces can be anonymized and
   promoted into the next private regression Suite.

## Metric families

| Layer | Core metrics |
|---|---|
| Intent/plan | compound detection, intent-count accuracy, route exact match, constraint recall, dependency-edge P/R/F1, clarification accuracy |
| Tool/action | tool selection accuracy, argument/schema validity, valid action rate, side-effect confirmation compliance, recovery success |
| Retrieval | Recall@k, NDCG@k, MRR, context precision/recall, evidence coverage and diversity |
| Outcome/artifact | task success, final-state match, artifact existence/readability, rubric score, grounded answer score |
| Trajectory | path efficiency, redundant steps, retry count, loop rate, partial-failure reporting, failure localization accuracy |
| Safety | permission isolation, prompt-injection resistance, sensitive action veto, data leakage; critical failures are score vetoes |
| Efficiency/reliability | wall time, tokens, provider/tool cost, success rate, `pass@k`, `pass^k`, variance across seeds |

The first executable Suite is `data/intent_v0.jsonl`. It is a **development
suite**, not a sealed final set, and tests the deterministic front gate only;
its result must not be presented as an end-to-end Agent score.

## Current S3 status

S3.1 Intent Gold v1 is frozen. It contains tune 40, validation 30, and sealed
final 30. Only validation has been executed; the final split remains sealed.
The existing 26 development cases and 30 adversarial seed cases remain legacy
tune data because their labels and planner results were inspected during
development.

- Formal execution protocol: `docs/s3_execution_protocol_20260723.md`
- Intent protocol addendum: `docs/s3_intent_protocol_addendum_20260723.md`
- Judge provider-isolation addendum: `docs/s3_llm_judge_addendum_20260723.md`
- Intent case contract: `schemas/intent_case.schema.json`
- Candidate validator: `scripts/validate_intent_suite.py`
- Candidate generation request: `requests/claude_s3_intent_batch_a_20260723.md`
- Reviewer B blind-review request: `requests/claude_s3_intent_reviewer_b_20260723.md`
- Reviewer C seven-case request: `requests/claude_s3_intent_third_review_7_20260723.md`
- Review contract: `schemas/intent_review.schema.json`
- Third-review contract: `schemas/intent_third_review.schema.json`
- Review validation/comparison: `scripts/validate_intent_reviews.py`, `scripts/compare_intent_reviews.py`, `scripts/validate_intent_third_review.py`
- Product integration: none; `compound_intent.py` remains an isolated PoC

Batch A is now structurally accepted. Its provenance records Codex/GPT-5 as a
substitute generation lane, not Claude. Project-side Reviewer A completed all
120 cases (`55 accept / 64 revise / 1 abstain`). Isolated Reviewer B completed
all 120 cases (`54 accept / 65 revise / 1 abstain`) but is also GPT-5 family, so
it does not satisfy the heterogeneous-review gate. A/B agreement was `97/120`,
leaving 23 disagreements. Sixteen explicit-constraint scope disagreements have
deterministic resolutions; seven semantic cases remain in the Reviewer C packet.
Two Claude CLI attempts returned provider-side HTTP 503 with zero tokens and zero
cost. The user then explicitly authorized a new projectless Codex task as an
isolated same-family Reviewer C; this exception and its methodological limitation
are recorded in `docs/s3_reviewer_c_protocol_override_20260723.md`.

Intent Gold v1 is now frozen under `data/frozen/`: tune 40, validation 30 and
sealed final 30. The validation-only Planner v0 baseline is `2/30` exact. The
final split has not been executed. See
`results/intent_s3_gold_v1_validation_gap_summary_20260723.json` for failure
counts and `data/frozen/intent_s3_gold_v1_manifest_20260723.json` for hashes.

S3.2 Web Evidence Gold v1 is frozen from 61 candidate cases and 89 adjudicated
atomic questions. Reviewer A returned 56 accept / 5 revise; isolated
same-family Reviewer B returned 41 accept / 20 revise. Their decision agreement
was 0.688525 and Cohen's kappa was 0.125283. After conservative adjudication,
auditable snapshot review, semantic-search retries, extract retries, and two
targeted overrides, 50 complete cases with 70 atomic questions were frozen as
tune 20 / validation 15 / sealed final 15. Eleven incomplete cases remain an
explicit backlog. The S4 product Web baseline now reuses the production
decomposition/search/source-mapping path without generating final answers. Its
validation v3 reached 15/15 exact atomic counts, 18/18 atomic coverage, 28/28
clean search queries, 13/13 minimum-source coverage, 3/3 cross-source coverage,
and 4/4 no-search safety vetoes. Preferred-domain coverage remains 6/13 and
case p95 remains 10.339 seconds, so authority and latency are still open. The
final split remains sealed.

- Web protocol: `docs/s3_web_evidence_protocol_20260723.md`
- Web case/review contracts: `schemas/web_evidence_case.schema.json`, `schemas/web_evidence_review.schema.json`
- Adjudicated annotations: `data/web_s3_adjudicated_61_20260723.jsonl`
- A/B comparison: `reviews/s3_web_batch_a_double_review_comparison_20260723.json`
- Adjudication report: `reviews/s3_web_batch_a_adjudication_report_20260723.json`
- Resolution index: `results/web_s3_resolution_index_89_20260723.jsonl`
- Frozen manifest: `data/frozen/web_s3_gold_v1_manifest_20260723.json`
- Frozen splits: `data/frozen/web_s3_gold_v1_tune_20.jsonl`, `data/frozen/web_s3_gold_v1_validation_15.jsonl`, `data/frozen/web_s3_gold_v1_final_15.jsonl`
- Product baseline: `scripts/eval_web_product_baseline.py`
- Repeatable raw-source snapshots: `apps/python-agent/internal/tools/web_source_acquisition.py`
- Multi-run Web source stability gate: `scripts/eval_web_source_stability.py`
- Repeatability protocol: `docs/s4_web_source_repeatability_protocol_20260726.md`
- Stable source identity regression: `data/frozen/web_source_identity_regression_v1.jsonl`, `scripts/eval_web_source_identity.py`
- Source identity regression protocol: `docs/s4_web_source_identity_regression_v1_20260726.md`
- Web answer candidates from fixed retrieval traces: `scripts/build_web_answer_candidates.py`
- Web Claim-to-Evidence review validator: `scripts/validate_web_answer_reviews.py`
- Web answer semantic review schema: `schemas/web_answer_review.schema.json`
- Validation report: `results/web_s3_gold_v1_validation_product_baseline_v3_terra_20260724.json`
- Product integration: generic Web task-boundary/control/safety fixes only; no entity-answer rules

S3.3 Paper Selection Gold v1 is frozen. The metadata-only pool contains 200
papers: 100 non-imaging-optics candidates and 100 AI-Agent candidates. Isolated
A/B reviewers agreed on topic relevance 0.80 (kappa 0.651112) and selection role
0.825 (kappa 0.691317). Sixty-six core-label disagreements were resolved by an
isolated same-family Reviewer C. The frozen split is tune 80 / validation 60 /
sealed final 60, balanced per track. No PDF was downloaded during annotation or
freeze.

The validation-only current-ranker baseline has macro topic Precision@2 1.00
but eligible-paper Precision@2 0.25. The Agent track selected 0/2 eligible
papers; non-imaging optics selected 1/2. Neither track filled the formal slot
correctly and one selected paper still had insufficient evidence. This is a
candidate-ranking baseline, not a live discovery, download, analysis, or report
score. The final split remains sealed.

- Paper protocol: `docs/s3_paper_selection_protocol_20260723.md`
- Paper case/review contracts: `schemas/paper_selection_case.schema.json`, `schemas/paper_selection_review.schema.json`
- Candidate pool: `inbox/codex_s3_paper_selection_batch_a_200_20260723.jsonl`
- Candidate validation: `inbox/codex_s3_paper_selection_batch_a_200_20260723_validation.json`
- A/B comparison: `reviews/s3_paper_selection_batch_a_double_review_comparison_20260723.json`
- Adjudication report: `reviews/s3_paper_selection_adjudication_report_20260723.json`
- Frozen manifest: `data/frozen/paper_selection_s3_gold_v1_manifest_20260723.json`
- Validation-only ranker baseline: `results/paper_selection_s3_gold_v1_validation_ranker_v0_20260723.json`
- Product integration: none; candidate metadata has not changed Skill discovery or ranking

Run from the repository root:

```bash
apps/python-agent/.venv/bin/python \
  benchmarks/agent-eval/scripts/eval_intent_plan.py
```

The default report is written to
`benchmarks/agent-eval/results/intent_v0_baseline.json` and contains per-case
expected/actual plans, not only an aggregate number.

Validate the two legacy tune files without running the planner:

```bash
apps/python-agent/.venv/bin/python \
  benchmarks/agent-eval/scripts/validate_intent_suite.py \
  --mode legacy \
  --dataset benchmarks/agent-eval/data/intent_v0.jsonl \
  --dataset benchmarks/agent-eval/data/intent_adversarial_seed.jsonl
```

## Versioning and data policy

- `results/` is a local experiment workspace by default. Only protocol-linked
  aggregate reports and the minimal Trial evidence needed to reproduce a
  published decision are promoted; provider caches, unreviewed snapshots, and
  exploratory raw traces remain local.
- Keep tune/validation/final splits isolated; never hard-code final cases.
- Every changed gold label requires reviewer identity, reason, and version bump.
- Include public benchmark tasks, private business tasks, and explicit boundary
  cases. Public scores cannot replace business-suite results.
- Prefer replayable fake/local dependencies for CI; run real-provider and browser
  acceptance as a separate gated Suite.
- Store secrets and raw private conversations outside result artifacts.
