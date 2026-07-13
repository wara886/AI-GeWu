# A6 Release Acceptance

## Scope

- Replace the stale root project description with verified Python product facts.
- Document the full local startup path and environment contract.
- Refresh architecture and operations documentation.
- Verify desktop, mobile, automatic light mode, explicit dark mode, and a real
  sandbox process panel in the browser.
- Run the complete release gate with the 49-case product RAG suite.

## Browser verification

The running client at `http://127.0.0.1:8080` was checked at desktop and
390x844 mobile viewports. The following were visible and non-overlapping:

- collapsible personal documents, technical library, conversations, and tasks
- knowledge, web, tool, SkillHub, theme, and account controls
- composer and proportional circular send button
- automatic theme resolving to system light mode
- explicit dark palette
- real Docker command result inside the unified process panel

Screenshots:

![Desktop client](../assets/client-desktop.jpg)

![Mobile client](../assets/client-mobile.jpg)

## Final gate

The final result is recorded after running:

```bash
cd apps/python-agent
.venv/bin/python scripts/release_gate.py \
  --base-url http://127.0.0.1:8080 \
  --rag-quality
```

## Verified result

Final gate passed against the live client on 2026-07-13:

- Python unit tests: 295 passed after web-search and Skill download regression additions
- Frozen v2.19 retrieval artifact: `NDCG@10=0.7246`,
  `Recall@10=0.6480`, `Hit@10=0.9800`
- Client smoke: passed
- User-isolated trace, failure, replay, and resume smoke: passed
- Two pinned GitHub Skill lifecycle checks: passed
- Research workflow: passed; report version 4; 10 temporary chunks removed
- Product RAG experience gate: 49/49 passed in 47.724 seconds
- Full product acceptance: 8/8 passed
- Browser console warnings and errors: none
