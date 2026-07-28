# Python Agent Runtime

This module contains the Python implementation of the AI-GeWu (格物) Agent runtime.

## Responsibilities

- Chat and Agent request handling.
- LLM client abstraction.
- RAG retrieval orchestration.
- Tool calling.
- Memory state management.
- Local demo frontend and Docker runtime files.

## Run

```bash
python -VV  # must be Python 3.10+
./scripts/repro_env.sh bootstrap
./scripts/repro_env.sh app
```

Start only the stateful dependencies with the repository-scoped Compose
project. Use the isolated profile when the default ports are already occupied:

```bash
./scripts/repro_env.sh up
./scripts/repro_env.sh up isolated
```

To run the application and dependencies entirely in containers, use `full`.
The application data is stored in the project-scoped `app_data` volume:

```bash
./scripts/repro_env.sh full
./scripts/repro_env.sh full isolated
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
