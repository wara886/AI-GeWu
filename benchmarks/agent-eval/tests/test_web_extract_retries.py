from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


CAPTURE = _module("capture_web_extract_retries")


def test_extract_capture_uses_raw_content_and_preserves_source_identity():
    query = "Docker Buildx 的 platform 参数如何指定目标平台？"
    url = "https://docs.docker.com/reference/cli/docker/buildx/build"
    base = {
        "snapshot_id": "web-snapshot-test-001-q1",
        "case_id": "web-test-001",
        "atomic_id": "q1",
        "query": query,
        "query_sha256": CAPTURE._sha_text(query),
        "expected_behavior": "answer",
        "required_min_sources": 1,
        "sources": [{
            "rank": 1,
            "title": "docker buildx build",
            "url": url,
            "domain": "docs.docker.com",
            "preferred_domain_match": True,
        }],
    }
    plan = {
        "snapshot_id": base["snapshot_id"],
        "query": query,
        "urls": [url],
        "extract_depth": "basic",
        "max_chunks_per_source": 3,
        "uses_reference_answer": False,
    }

    def call_extract(payload):
        assert payload["query"] == query
        return {"results": [{"url": url, "raw_content": "Use --platform with target platforms."}]}, 2

    snapshot, attempts = CAPTURE.capture_extract_plan(
        base, plan, call_extract, lambda value: str(value), "2026-07-23T00:00:00Z"
    )
    assert attempts == 2
    assert snapshot["capture_status"] == "success"
    assert snapshot["sources"][0]["snippet"].startswith("Use --platform")
    assert snapshot["sources"][0]["url"] == url
    assert snapshot["request_count"] == 2


def test_extract_capture_records_one_failure_without_raising():
    query = "杭州当前气温是多少？"
    base = {
        "snapshot_id": "web-snapshot-test-001-q1",
        "case_id": "web-test-001",
        "atomic_id": "q1",
        "query": query,
        "query_sha256": CAPTURE._sha_text(query),
        "expected_behavior": "answer",
        "required_min_sources": 1,
        "sources": [],
    }
    plan = {
        "snapshot_id": base["snapshot_id"],
        "query": query,
        "urls": ["https://open-meteo.com/"],
        "extract_depth": "basic",
        "max_chunks_per_source": 3,
        "uses_reference_answer": False,
    }

    class ProviderError(RuntimeError):
        http_attempts = 3

    def call_extract(_payload):
        raise ProviderError("timeout")

    snapshot, attempts = CAPTURE.capture_extract_plan(
        base, plan, call_extract, lambda value: str(value), "2026-07-23T00:00:00Z"
    )
    assert attempts == 3
    assert snapshot["capture_status"] == "error"
    assert snapshot["request_count"] == 3
    assert snapshot["sources"] == []
