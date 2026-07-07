# Python Agent Runtime

This module contains the Python implementation of the AGI-saber Agent runtime.

## Responsibilities

- Chat and Agent request handling.
- LLM client abstraction.
- RAG retrieval orchestration.
- Tool calling.
- Memory state management.
- Local demo frontend and Docker runtime files.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Use environment variables or local config files for real credentials. Do not commit API keys.

For the repeatable client demo path, see [docs/demo_runbook.md](../../docs/demo_runbook.md).

## Import Benchmark Knowledge Base

The product UI only searches documents stored in the Python agent runtime.
Import the formal benchmark chunks before validating the 1,500-document knowledge base through the page:

```bash
cd apps/python-agent
python scripts/import_benchmark_chunks.py
```

By default this imports chunks into PostgreSQL and Elasticsearch only. It does
not call embedding APIs and does not spend model tokens. To test on a small
sample first:

```bash
python scripts/import_benchmark_chunks.py --limit 100
```

Milvus vector insertion is opt-in because it generates embeddings:

```bash
python scripts/import_benchmark_chunks.py --with-embeddings
```
