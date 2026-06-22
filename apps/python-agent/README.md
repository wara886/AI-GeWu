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

