#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda is required. Install Miniconda/Anaconda first." >&2
    exit 1
fi

conda create -y -p "$PROJECT_DIR/.venv" python=3.12 pip
"$PROJECT_DIR/.venv/bin/python" -m pip install -r "$PROJECT_DIR/requirements.txt"
"$PROJECT_DIR/.venv/bin/python" -m pip check
"$PROJECT_DIR/.venv/bin/python" -m pytest -q "$PROJECT_DIR/tests"
