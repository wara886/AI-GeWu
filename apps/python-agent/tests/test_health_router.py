import asyncio
from types import SimpleNamespace

from internal.handler.health_router import create_health_router


def config(**overrides):
    values = {
        "pg_host": "",
        "milvus_host": "",
        "es_addresses": [],
        "kafka_brokers": [],
        "neo4j_enabled": False,
        "sandbox_enabled": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def infrastructure(**states):
    defaults = {
        "postgresql": "memory-mode",
        "milvus": "memory-mode",
        "elasticsearch": "memory-mode",
        "kafka": "memory-mode",
        "neo4j": "disabled",
    }
    defaults.update(states)
    return SimpleNamespace(ready=SimpleNamespace(**defaults), _pg=None)


def invoke(inf, cfg, path):
    router = create_health_router(inf, cfg)
    route = next(item for item in router.routes if item.path == path)
    return asyncio.run(route.endpoint())


def test_liveness_and_optional_dependencies_are_healthy():
    inf = infrastructure()
    cfg = config()

    assert invoke(inf, cfg, "/healthz") == "ok"
    assert invoke(inf, cfg, "/readyz").status_code == 200
    health = invoke(inf, cfg, "/health")
    assert health["status"] == "ok"
    assert health["degraded_dependencies"] == []


def test_configured_unavailable_dependency_is_degraded_but_not_required(monkeypatch):
    monkeypatch.delenv("AGI_READY_REQUIRED", raising=False)
    inf = infrastructure(milvus="memory-mode")
    cfg = config(milvus_host="milvus")

    health = invoke(inf, cfg, "/health")
    assert health["status"] == "degraded"
    assert health["degraded_dependencies"] == ["milvus"]
    assert invoke(inf, cfg, "/readyz").status_code == 200


def test_required_dependency_failure_returns_503(monkeypatch):
    monkeypatch.setenv("AGI_READY_REQUIRED", "milvus")
    inf = infrastructure(milvus="disconnected")
    cfg = config(milvus_host="milvus")

    response = invoke(inf, cfg, "/readyz")

    assert response.status_code == 503
    assert response.body.decode("utf-8") == "not ready: milvus"


def test_sandbox_status_route_keeps_public_contract():
    response = invoke(infrastructure(), config(), "/api/sandbox/status")

    assert response["success"] is True
    assert "sandbox" in response
