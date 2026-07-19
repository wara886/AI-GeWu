---
name: paper-daily-digest
description: Build a daily, traceable four-paper research digest by finding and downloading two frontier or top-venue papers in non-imaging optics and two in AI Agent research, then extracting summaries, abstracts, innovations, experimental results, and permitted figures into a polished Chinese Word report. Use for requests such as “论文日报”, “今日四篇论文”, “每天下载论文”, “非成像光学前沿”, “Agent 前沿论文”, or an explicitly scheduled daily literature run.
---

# 论文前沿日报

Produce one reproducible run under an immutable per-user task directory containing four PDFs, `manifest.json`, analysis JSON, optional figures, and a Chinese `.docx` report.

This workflow belongs to the AI-Saber application. Installing or enabling the
Skill only makes it available to AI-Saber and must not start a download when
Codex or AI-Saber opens. A real run requires an explicit AI-Saber UI/API command,
or an AI-Saber schedule that the user explicitly enabled; schedules are disabled
by default.

Use `dry-run` first when the user asks what will happen or explicitly says not
to download. Use `execute` only after a clear command such as “运行/执行/下载/生成日报”
or the exact `$paper-daily-digest` command. The application executes only the
allow-listed catalog scripts in a background task; never build a shell command
from user text.

When a completed task exists and the user explicitly asks “再下载两篇论文” or
“追加两篇论文”, start a new immutable incremental run instead of reusing the
completed task. Select one new non-imaging-optics paper and one new AI Agent
paper, scan all earlier manifests for duplicates, and generate a separate
two-paper Word report. The completed task card exposes the same action as
“再下载 2 篇”.

## Run the workflow

1. Search both tracks independently: non-imaging optics and AI Agent systems. Select exactly two papers per track.
2. Prefer OpenAlex, Semantic Scholar, arXiv, Crossref metadata, publisher pages, and Unpaywall. Configure `AGI_OPENALEX_API_KEY` because the current OpenAlex API uses keys and quotas; `AGI_SEMANTIC_SCHOLAR_API_KEY` is optional but improves reliability. Use Google Scholar only for human-visible discovery or citation cross-checking; do not automate scraping, bypass CAPTCHA, or download from unauthorized mirrors.
3. Rank candidates by topical fit, publication recency, venue/reputation, demonstrated novelty, experimental evidence, and availability of a lawful PDF. Select one latest-frontier item and one peer-reviewed formal publication per track when available. Exclude records marked retracted. Deduplicate by DOI, arXiv ID, normalized/fuzzy title, normalized source URL, and downloaded SHA-256; store PDFs by content hash.
4. Before downloading, scan the current user's earlier manifests. Skip every paper already downloaded on a previous date. If today's complete four-paper manifest and artifacts already exist, reuse them without network requests; if today's run is partial, reuse its valid PDFs and fetch only the missing papers.
5. Download only open-access or author-provided PDFs. Record the landing URL, PDF URL, DOI/arXiv ID, venue, date, authors, license when known, retrieval timestamp, and SHA-256. If fewer than four new lawful PDFs are available after historical deduplication, widen the approved search window and report any remaining shortfall instead of reusing an old paper or fabricating one.
6. Read the full paper page-by-page in bounded chunks, not only the abstract or the first/last pages. Preserve extracted tables and use OCR for low-text scanned pages when Tesseract is available. For every paper distinguish authors’ claims from your interpretation and use `未报告` for absent values.
7. Extract: one-sentence takeaway, Chinese overview, a faithful Chinese abstract paraphrase, a 120–240 Chinese-character “这篇论文值得看的地方” section naming the figure/method/result that repays close reading and its target reader, 3–5 innovations, method/data setup, baselines, metrics, limitations, reproducibility assets, and exact final experimental results with units and direction of improvement. Link to the publisher abstract; do not reproduce a full copyrighted abstract unless its license explicitly permits reuse.
8. Build a cross-paper comparison table. Normalize comparable metrics only when definitions match; otherwise keep separate columns and explain incompatibility.
9. Include at most one key figure per paper when the license explicitly permits attributed reuse and the evidence page can be located. Prefer a complete raster figure; for a vector figure capture the figure together with its matching caption. Otherwise create a new chart from jointly verified numeric data or insert a labeled reason/source link without copying the figure. Center figures as inline objects, keep them within 14 cm width and 13 cm height, add descriptive alt text, put figure captions below and table captions above, and never crop axes, legends, or units. Inline placement must remain stable when users resize an image in Word.
10. Generate an A4 Word report with a title page, run metadata, executive summary, four-paper dashboard, two domain sections, one subsection per paper, figures near the discussion, comparison table, limitations, and linked references. Use 黑体一号（26 pt）for the report title, 黑体四号（14 pt）for all section/subsection headings, 宋体小四（12 pt）for Chinese body text, and Times New Roman 小四（12 pt）for Latin letters and numbers. Preserve the existing restrained blue/teal palette, use page breaks between domains, and keep tables within page width.
11. Validate that the folder contains exactly the four manifest PDFs, all files open, every result in the table jointly matches metric, value, baseline and context on a page/table/figure, every URL is clickable, the report contains no placeholder text, and the manifest matches the folder. Remove stale PDFs left by an older same-day run. Mark anything that cannot be verified as `待人工核验`; never present it as verified. Terminal task artifacts are retained for 30 days by default (`AGI_PAPER_RETENTION_DAYS`).

Use `scripts/fetch_papers.py` to create a dated folder and obtain lawful candidate PDFs. After producing `digest.json` with the schema in `references/sources-and-schema.md`, run `scripts/build_digest_docx.py` to render the Word report.

Application endpoints:

- `POST /api/skills/paper-daily-digest/run` with `mode=dry-run` to preview without network or file writes.
- The same endpoint with `mode=execute` to queue the trusted workflow.
- `GET /api/skills/paper-daily-digest/tasks/{task_id}` to inspect progress, errors, trace, and artifacts.
- `POST /api/skills/paper-daily-digest/schedule` to explicitly enable or disable an AI-Saber persistent daily run; the default proposed time is 08:00 Asia/Shanghai, but the schedule remains off until the user enables it.

## Selection guardrails

- “Frontier” means recent and methodologically meaningful, not merely highly cited.
- “Top venue” is evidence, not a substitute for reading the methods and results.
- For non-imaging optics, include terms such as CPC, freeform concentrator, étendue, solar concentrator, illumination, and ray tracing; exclude medical imaging unless the paper materially advances non-imaging optical design.
- For Agents, prioritize planning, tool use, memory, multi-agent coordination, evaluation, reliability, safety, and embodied/web agents; exclude papers that only rename a standard LLM pipeline as an agent.
- Never invent bibliographic metadata, abstracts, innovations, figures, or experimental numbers.

## Trigger examples

- `论文日报`
- `使用论文下载 Skill`
- `帮我运行论文下载技能`
- `再下载两篇论文`
- `追加两篇论文`
- `今天的四篇论文`
- `运行 paper-daily-digest`
- `每天下载两篇非成像光学和两篇 Agent 论文并生成 Word`
- `$paper-daily-digest`
