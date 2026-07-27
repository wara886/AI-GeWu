from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


CAPTURE = _module("capture_web_evidence_snapshots")
VALIDATE = _module("validate_web_evidence_snapshots")


def _atomic(**overrides):
    value = {
        "id": "q1",
        "question": "FastAPI Depends 的作用是什么？",
        "expected_behavior": "answer",
        "reference_answer": {"mode": "evidence_at_runtime", "values": [], "note": ""},
        "evidence_policy": {"min_sources": 1, "preferred_domains": ["fastapi.tiangolo.com"]},
    }
    value.update(overrides)
    return value


def test_parser_extracts_sources_and_preferred_domain():
    payload = "Tavily 搜索结果：x\n\n1. 官方文档\nhttps://fastapi.tiangolo.com/tutorial/dependencies/\nDepends 说明"
    rows = CAPTURE.parse_search_output(payload, ["fastapi.tiangolo.com"])
    assert len(rows) == 1
    assert rows[0]["preferred_domain_match"] is True
    assert rows[0]["evidence_label"] == "unreviewed"


def test_search_query_resolves_followup_with_subject():
    atomic = _atomic(
        question="该 Redis 稳定版对应的官方发布说明是什么？",
        subject="Redis latest stable release notes",
    )
    query = CAPTURE.build_search_query(atomic)
    assert query.startswith("Redis latest stable release notes")
    assert "该 Redis" in query


def test_must_abstain_performs_no_request():
    atomic = _atomic(expected_behavior="must_abstain", reference_answer={"mode": "abstain", "values": [], "note": ""})
    called = False

    def search(_args):
        nonlocal called
        called = True
        raise AssertionError("must not search")

    snapshot = CAPTURE.capture_atomic("web-test-001", atomic, search, "2026-07-23T00:00:00Z")
    assert called is False
    assert snapshot["capture_status"] == "skipped_policy"
    assert VALIDATE.validate_snapshot(snapshot) == []


def test_successful_capture_is_structurally_valid():
    result = SimpleNamespace(
        success=True,
        payload="Tavily 搜索结果：x\n\n1. 官方文档\nhttps://fastapi.tiangolo.com/tutorial/dependencies/\nDepends 说明",
        error=None,
    )
    snapshot = CAPTURE.capture_atomic("web-test-001", _atomic(), lambda _args: result, "2026-07-23T00:00:00Z")
    assert snapshot["capture_status"] == "success"
    assert snapshot["policy_precheck"] == "pass"
    assert VALIDATE.validate_snapshot(snapshot) == []


def test_error_capture_preserves_no_secret_payload():
    error = SimpleNamespace(message="network unavailable")
    result = SimpleNamespace(success=False, payload="", error=error)
    snapshot = CAPTURE.capture_atomic("web-test-001", _atomic(), lambda _args: result, "2026-07-23T00:00:00Z")
    assert snapshot["capture_status"] == "error"
    assert snapshot["sources"] == []
    assert VALIDATE.validate_snapshot(snapshot) == []


def test_capture_records_provider_request_count_when_available():
    result = SimpleNamespace(
        success=True,
        payload="Tavily 搜索结果：x\n\n1. 官方文档\nhttps://fastapi.tiangolo.com/docs\nDepends",
        error=None,
    )

    def search(_args):
        return result

    search.last_provider_request_count = 3
    snapshot = CAPTURE.capture_atomic("web-test-001", _atomic(), search, "2026-07-23T00:00:00Z")
    assert snapshot["request_count"] == 3
    assert VALIDATE.validate_snapshot(snapshot) == []


def test_pending_dependency_is_valid_without_search():
    result = SimpleNamespace(
        success=True,
        payload="Tavily 搜索结果：x\n\n1. 官方文档\nhttps://fastapi.tiangolo.com/docs\nDepends",
        error=None,
    )
    snapshot = CAPTURE.capture_atomic("web-test-001", _atomic(), lambda _args: result, "2026-07-23T00:00:00Z")
    snapshot.update({
        "capture_status": "pending_dependency",
        "backend": "none",
        "request_count": 0,
        "duration_ms": 0,
        "sources": [],
        "preferred_source_count": 0,
        "policy_precheck": "pending_review",
        "error": "upstream identity required",
    })
    assert VALIDATE.validate_snapshot(snapshot) == []
