# Experimental Data Tools

The community crawler and synthetic article generators are retained for local
experiments and smoke tests only. Their outputs must not be copied into
`data/corpus/`, `data/chunks/`, `data/golden_queries/`, or formal metrics.

- `01_crawl_community.py`: Juejin/CSDN/SegmentFault collection.
- `../generate_articles*.py`: synthetic long-article fixtures.

Formal collection always starts with `scripts/01_collect_official.py`.
