---
name: scientific-brainstorming
description: Generate, challenge, score, and refine testable scientific research questions, hypotheses, and innovation claims. Use when users ask for research topic ideation, hypothesis generation, innovation-point screening, thesis direction comparison, non-imaging optics ideas, Agent research ideas, or a defensible experiment-ready research plan.
---

# 科研选题与创新推演

Turn a broad direction into a short list of falsifiable, evidence-aware research ideas.

## Workflow

1. Define the domain boundary, target user or scientific problem, available data/equipment/compute, time horizon, and forbidden directions.
2. Build a compact state-of-the-art map: established facts, active debates, recent capability jumps, and known bottlenecks. Mark unsupported assumptions.
3. Generate ideas across at least four mechanisms: new method, new measurement/evaluation, cross-domain transfer, and failure/safety analysis.
4. Express each idea as `If X under condition C, then measurable Y changes versus baseline B because mechanism M`.
5. Challenge every idea with the strongest alternative explanation, leakage/confound risk, feasibility bottleneck, and likely negative result.
6. Score novelty, scientific value, falsifiability, feasibility, resource fit, and evidence gap using the rubric in `references/idea-rubric.md`.
7. Keep the best 3–5 ideas. For each, specify the minimum decisive experiment, metrics, baselines, ablation, failure criterion, and next literature query.

Do not call an idea innovative only because the exact wording was not found. Separate novelty of question, method, data, evaluation, and application.

## Output

Return: problem framing, evidence gaps, candidate table, adversarial critique, ranked shortlist, and a 2-week minimum validation plan. Label facts, hypotheses, and speculation separately.
