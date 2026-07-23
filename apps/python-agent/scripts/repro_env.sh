#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$APP_ROOT/docker-compose.yml"
ACTION="${1:-status}"
PROFILE="${2:-default}"

export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-agi-saber-1x}"

if [[ "$PROFILE" == "isolated" ]]; then
  export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME_ISOLATED:-agi-saber-1x-s2}"
  export AGI_PG_HOST_PORT="${AGI_PG_HOST_PORT:-55432}"
  export AGI_ES_HOST_PORT="${AGI_ES_HOST_PORT:-59200}"
  export AGI_MILVUS_HOST_PORT="${AGI_MILVUS_HOST_PORT:-59530}"
  export AGI_MILVUS_HEALTH_HOST_PORT="${AGI_MILVUS_HEALTH_HOST_PORT:-59091}"
  export AGI_KAFKA_HOST_PORT="${AGI_KAFKA_HOST_PORT:-59092}"
  export AGI_NEO4J_HTTP_HOST_PORT="${AGI_NEO4J_HTTP_HOST_PORT:-57474}"
  export AGI_NEO4J_BOLT_HOST_PORT="${AGI_NEO4J_BOLT_HOST_PORT:-57687}"
  export AGI_APP_HOST_PORT="${AGI_APP_HOST_PORT:-58080}"
fi

compose=(docker compose -f "$COMPOSE_FILE")
dependencies=(postgres elasticsearch etcd minio milvus kafka neo4j)

case "$ACTION" in
  bootstrap)
    python_bin="${PYTHON_BIN:-python}"
    "$python_bin" -c 'import sys; assert sys.version_info >= (3, 10), f"Python 3.10+ required, got {sys.version.split()[0]}"'
    "$python_bin" -m venv "$APP_ROOT/.venv"
    "$APP_ROOT/.venv/bin/python" -m pip install --upgrade 'pip<26'
    "$APP_ROOT/.venv/bin/python" -m pip install -r "$APP_ROOT/requirements-dev.txt"
    ;;
  up)
    "${compose[@]}" up -d --wait "${dependencies[@]}"
    ;;
  full)
    # Full containerized runtime. This deliberately goes through the same
    # profile setup above so an isolated project never falls back to the
    # default host ports.
    "${compose[@]}" up -d --build --wait
    ;;
  down)
    # Deliberately preserves named volumes. Removing user data requires a
    # separate, explicit manual decision and is never part of a smoke test.
    "${compose[@]}" down
    ;;
  status)
    "${compose[@]}" ps
    ;;
  config)
    "${compose[@]}" config
    ;;
  app)
    cd "$APP_ROOT"
    exec "${PYTHON_BIN:-$APP_ROOT/.venv/bin/python}" main.py
    ;;
  verify)
    port="${AGI_APP_HOST_PORT:-8080}"
    curl -fsS "http://127.0.0.1:${port}/health"
    printf '\n'
    curl -fsS "http://127.0.0.1:${port}/readyz"
    printf '\n'
    curl -fsS "http://127.0.0.1:${port}/api/sandbox/status"
    printf '\n'
    ;;
  *)
    echo "usage: $0 {bootstrap|up|full|down|status|config|app|verify} [default|isolated]" >&2
    exit 2
    ;;
esac
