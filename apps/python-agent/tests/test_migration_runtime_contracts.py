import importlib.util
import json
from pathlib import Path

from internal.runtime.graph import DEFAULT_EXECUTOR_VERSION, GraphCallResult, GraphRuntime


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "export_runtime_contract_baseline.py"
SPEC = importlib.util.spec_from_file_location("export_runtime_contract_baseline", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _parse_sse(path: Path):
    events = []
    current = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            if current:
                events.append(current)
                current = {}
            continue
        if line.startswith(":"):
            continue
        field, value = line.split(":", 1)
        current[field] = value.strip()
    if current:
        events.append(current)
    for event in events:
        json.loads(event["data"])
    return events


def test_checkpoint_v1_fixtures_are_parseable_and_json_portable(tmp_path):
    versions = MODULE.export_checkpoint_fixtures(tmp_path)

    assert set(versions.values()) == {"graph-runtime-v1"}
    for name in versions:
        checkpoint = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        GraphRuntime.from_checkpoint(
            checkpoint,
            lambda *_args: GraphCallResult(True, payload="resume"),
            expected_executor_version=DEFAULT_EXECUTOR_VERSION,
        )


def test_checkpoint_rejects_python_only_runtime_types():
    try:
        MODULE._assert_json_portable({"bad": ("tuple",)})
    except TypeError as exc:
        assert "$.bad" in str(exc)
        assert "tuple" in str(exc)
    else:
        raise AssertionError("tuple must not cross the Python/Java checkpoint boundary")


def test_sse_v1_fixtures_have_terminal_contracts_generated_by_current_encoder(tmp_path):
    root = tmp_path / "sse"
    MODULE.export_sse_fixtures(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

    for name, expected in manifest["fixtures"].items():
        events = _parse_sse(root / name)
        names = [event["event"] for event in events]
        assert names == expected["event_sequence"]
        assert names[-1] == "done"
    error_events = _parse_sse(root / "chat-error.sse")
    assert json.loads(error_events[-1]["data"]) == {"success": False}


def test_database_baseline_is_captured_from_python_schema_migrator(tmp_path):
    manifest = MODULE.export_database_baseline(tmp_path)
    ddl = (tmp_path / "python-bootstrap.sql").read_text(encoding="utf-8")

    assert manifest["statement_count"] >= 65
    assert manifest["python_migration_version"] == 2
    assert manifest["single_writer_m0_m1"] == "python-runtime"
    assert manifest["checkpoint_version_default"] == "graph-runtime-v1"
    assert {"agent_runs", "agent_run_events", "agent_checkpoints", "schema_migrations"} <= set(
        manifest["tables"]
    )
    assert "checkpoint_version TEXT NOT NULL DEFAULT 'graph-runtime-v1'" in ddl
    assert manifest["sha256"] == MODULE.hashlib.sha256(ddl.encode("utf-8")).hexdigest()


def test_m2_shadow_contract_is_deterministic_and_has_no_production_side_effects(tmp_path):
    contract = MODULE.export_shadow_contract(tmp_path / "shadow", tmp_path / "checkpoint")
    golden = json.loads(
        (tmp_path / "checkpoint" / "simple-analysis.json").read_text(encoding="utf-8")
    )

    assert contract["topological_order"] == [
        "validate_and_normalize",
        "generate_analysis",
        "finalize_result",
    ]
    assert len(contract["cases"]) == 10
    assert contract["production_side_effects"] == 0
    assert golden["value"]["checkpoint_version"] == "graph-runtime-v2"
    assert golden["sha256"] == MODULE.hashlib.sha256(
        golden["canonical_json"].encode("utf-8")
    ).hexdigest()
