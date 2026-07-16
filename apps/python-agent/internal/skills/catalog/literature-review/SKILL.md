---
name: literature-review
description: Conduct a structured, traceable literature review with explicit search strategy, deduplication, evidence matrix, thematic synthesis, contradiction analysis, and research-gap identification. Use for literature surveys, related-work sections, state-of-the-art reviews, paper comparison, citation verification, PRISMA-style screening, non-imaging optics reviews, or AI Agent research reviews.
---

# 结构化文献综述

Build a review whose claims can be traced back to specific papers and evidence.

## Workflow

1. Convert the question into population/system, intervention/method, comparator, outcome, domain, and time window where applicable.
2. Record databases, exact queries, filters, search date, inclusion/exclusion criteria, and screening counts.
3. Deduplicate DOI, arXiv ID, and normalized title. Keep preprint and published versions linked rather than counting both as independent evidence.
4. Screen title/abstract, then full text. Record exclusion reasons; do not silently discard contradictory or negative findings.
5. Fill the evidence matrix in `references/evidence-matrix.md` with method, data, baselines, metrics, main result, uncertainty, limitations, and reproducibility assets.
6. Organize synthesis by mechanisms or research questions, not by a paper-by-paper list. Compare where datasets and metrics are truly compatible.
7. Separate consensus, disagreement, missing evidence, methodological weakness, and promising research gaps.
8. Verify every citation, DOI, year, venue, and quoted claim before finalizing.

## Output

Return the search protocol, screening summary, thematic synthesis, evidence matrix, contradiction map, research gaps, and references. Never invent sources or use a citation to support a claim it does not contain.
