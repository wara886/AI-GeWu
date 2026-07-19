# Sources and digest schema

## Source order

1. OpenAlex for discovery, open-access status, concepts, venue, DOI, and OA locations. Set `AGI_OPENALEX_API_KEY`; anonymous availability must not be assumed.
2. Semantic Scholar for citation context and paper metadata when its public API is available.
3. arXiv for recent Agent and optics preprints and author-hosted PDFs.
4. Crossref for DOI/venue metadata and publication status.
5. Unpaywall or the publisher/author repository for lawful full text.
6. Google Scholar only for manual discovery/citation cross-checking. Do not scrape or bypass CAPTCHA.

Search a 30-day window first, then widen to 120, 365, and at most 730 days if a track lacks enough eligible lawful PDFs. A classic/top-venue paper may replace one recent item only when it materially improves the digest and the reason is stated.

Before selection, load every earlier `manifest.json` under the current user's paper root. Exclude matching DOI, version-normalized arXiv ID, normalized title, landing/PDF URL, and SHA-256. A complete same-day run is immutable and must be reused without network access. A partial same-day run may reuse its valid PDFs and download only missing slots. The final dated folder must contain exactly the four PDF paths named by its manifest.

## `digest.json`

```json
{
  "date": "YYYY-MM-DD",
  "title": "非成像光学与 Agent 论文前沿日报",
  "retrieved_at": "ISO-8601",
  "selection_note": "selection rationale",
  "papers": [
    {
      "track": "非成像光学|Agent",
      "title": "paper title",
      "authors": ["A. Author"],
      "venue": "venue or arXiv",
      "published": "YYYY-MM-DD",
      "doi": "",
      "arxiv_id": "",
      "landing_url": "https://...",
      "pdf_path": "absolute or digest-relative path",
      "sha256": "",
      "license": "",
      "one_liner": "",
      "overview_zh": "",
      "abstract_original": "",
      "abstract_zh": "",
      "why_read": "最值得关注的图、方法或结论，以及适合哪类读者",
      "innovations": [""],
      "method": "",
      "data_setup": "",
      "baselines": [""],
      "limitations": [""],
      "reproducibility": "",
      "results": [
        {
          "metric": "",
          "value": "",
          "baseline": "",
          "delta": "",
          "higher_is_better": true,
          "evidence_location": "p. 8, Table 2",
          "evidence_quote": "short supporting excerpt",
          "evidence_verified": true,
          "evidence_page": 8,
          "evidence_excerpt": "programmatically located excerpt"
        }
      ],
      "figure_path": "",
      "figure_caption": "",
      "figure_source": "原论文页码与许可证，或已核验数值重绘说明",
      "figure_unavailable_reason": ""
    }
  ]
}
```

Require exactly four papers, two per track. `why_read` must be evidence-based and
identify the figure, method, or result that repays close reading; it must not be
generic praise. Use `未报告` rather than guessing missing experimental fields.

The application also writes `run.json` beside the digest. It records task ID,
stage, progress, timestamps, failure text, trace messages, and final artifact
paths. A failed run must keep `manifest.json` and `run.json` for diagnosis.
