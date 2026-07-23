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

S3.0 started on 2026-07-23. The evaluation contracts, candidate lifecycle,
validator, and Claude Batch A request are active, but no validation/final Gold
Set has been frozen. The existing 26 development cases and 30 adversarial seed
cases are legacy tune data because their labels and planner results have already
been inspected during development.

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

- Keep tune/validation/final splits isolated; never hard-code final cases.
- Every changed gold label requires reviewer identity, reason, and version bump.
- Include public benchmark tasks, private business tasks, and explicit boundary
  cases. Public scores cannot replace business-suite results.
- Prefer replayable fake/local dependencies for CI; run real-provider and browser
  acceptance as a separate gated Suite.
- Store secrets and raw private conversations outside result artifacts.
