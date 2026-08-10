import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "export_openapi_baseline.py"
SPEC = importlib.util.spec_from_file_location("export_openapi_baseline", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_inventory_requires_explicit_migration_classification():
    schema = {
        "paths": {
            "/healthz": {"get": {"operationId": "healthz", "responses": {"200": {}}}},
            "/api/chat/stream": {
                "post": {
                    "operationId": "stream",
                    "requestBody": {
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ChatRequest"}}}
                    },
                    "responses": {"200": {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
                }
            },
        }
    }

    rows = MODULE.build_inventory(schema, frontend_sources="fetch('/api/chat/stream')")

    assert rows == [
        {
            "method": "POST",
            "path": "/api/chat/stream",
            "operation_id": "stream",
            "auth_required": "conditional",
            "streaming": "true",
            "request_schema": "ChatRequest",
            "response_schema": "string",
            "current_runtime_owner": "python",
            "migration_strategy": "JAVA_PROXY_PYTHON",
            "target_owner": "python-runtime",
            "cutover_phase": "M1",
            "forward_identity_headers": "Authorization|X-Anonymous-Session|Cookie",
            "frontend_consumer": "true",
            "notes": "SSE v1 compatibility required",
        },
        {
            "method": "GET",
            "path": "/healthz",
            "operation_id": "healthz",
            "auth_required": "false",
            "streaming": "false",
            "request_schema": "",
            "response_schema": "",
            "current_runtime_owner": "python",
            "migration_strategy": "JAVA_NATIVE",
            "target_owner": "java-control-plane",
            "cutover_phase": "M1",
            "forward_identity_headers": "",
            "frontend_consumer": "false",
            "notes": "",
        },
    ]


def test_real_openapi_export_covers_all_routes(tmp_path):
    openapi_path = tmp_path / "python-baseline.json"
    inventory_path = tmp_path / "api-inventory.csv"

    path_count, operation_count = MODULE.export_contract(openapi_path, inventory_path)

    assert path_count >= 76
    assert operation_count >= 83
    assert '"/api/chat/stream"' in openapi_path.read_text(encoding="utf-8")
    inventory = inventory_path.read_text(encoding="utf-8")
    assert "JAVA_NATIVE" in inventory
    assert "JAVA_PROXY_PYTHON" in inventory
    assert "/api/chat/stream" in inventory


def test_m1_keeps_existing_runtime_and_auth_routes_behind_python_proxy():
    schema = {
        "paths": {
            "/api/auth/login": {"post": {"operationId": "login", "responses": {"200": {}}}},
            "/api/tasks/{task_id}/result": {
                "get": {"operationId": "task_result", "responses": {"200": {}}}
            },
            "/api/background/tasks/{task_id}/cancel": {
                "post": {"operationId": "cancel_task", "responses": {"200": {}}}
            },
        }
    }

    rows = MODULE.build_inventory(schema)

    assert {row["migration_strategy"] for row in rows} == {"JAVA_PROXY_PYTHON"}
    assert {row["target_owner"] for row in rows} == {"python-runtime"}
    assert {row["cutover_phase"] for row in rows} == {"M1"}
    assert {row["forward_identity_headers"] for row in rows} == {
        "Authorization|X-Anonymous-Session|Cookie"
    }
