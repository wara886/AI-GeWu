from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


CAPTURE = _module("capture_web_targeted_retries")
MERGE = _module("merge_web_targeted_retry_batches")
VALIDATE = _module("validate_web_targeted_retry_plan")


def _base():
    query = "Docker Buildx 的 platform 参数如何指定目标平台？"
    return {
        "snapshot_id": "web-snapshot-test-001-q1",
        "case_id": "web-test-001",
        "atomic_id": "q1",
        "query": query,
        "query_sha256": CAPTURE._sha_text(query),
        "expected_behavior": "answer",
        "required_min_sources": 1,
    }


def _plan():
    return {
        "snapshot_id": "web-snapshot-test-001-q1",
        "gap_reason": "The original snippet omitted the option value format.",
        "queries": ["docker buildx build --platform option site:docs.docker.com"],
        "include_domains": ["docs.docker.com"],
        "max_results_per_query": 4,
        "search_depth": "basic",
        "uses_reference_answer": False,
    }


def test_retry_plan_contract_rejects_reference_answer_usage():
    plan = _plan()
    assert VALIDATE.validate_plan(plan) == []
    plan["uses_reference_answer"] = True
    assert "uses_reference_answer must be false" in VALIDATE.validate_plan(plan)


def test_targeted_retry_preserves_auditable_http_count():
    def call_tavily(_payload):
        return ({"results": [{
            "title": "docker buildx build",
            "url": "https://docs.docker.com/reference/cli/docker/buildx/build/",
            "content": "Use --platform with a comma-separated list of target platforms.",
            "score": 0.9,
        }]}, 2)

    snapshot, attempts = CAPTURE.capture_plan(
        _base(), _plan(), call_tavily,
        lambda rows, **_kwargs: rows,
        lambda value: str(value),
        "2026-07-23T00:00:00Z",
    )
    assert attempts == 2
    assert snapshot["request_count"] == 2
    assert snapshot["capture_status"] == "success"
    assert snapshot["preferred_source_count"] == 1
    assert snapshot["review_status"] == "proposed"


def test_targeted_retry_deduplicates_sources_across_queries():
    plan = _plan()
    plan["queries"].append("docker platform list docs")

    def call_tavily(_payload):
        return ({"results": [{
            "title": "Docker docs",
            "url": "https://docs.docker.com/reference/cli/docker/buildx/build/",
            "content": "platform reference",
            "score": 0.9,
        }]}, 1)

    snapshot, attempts = CAPTURE.capture_plan(
        _base(), plan, call_tavily,
        lambda rows, **_kwargs: rows,
        lambda value: str(value),
        "2026-07-23T00:00:00Z",
    )
    assert attempts == 2
    assert len(snapshot["sources"]) == 1


def test_targeted_retry_caps_review_surface_at_eight_sources():
    def call_tavily(_payload):
        return ({"results": [{
            "title": f"Docker docs {index}",
            "url": f"https://docs.docker.com/reference/{index}",
            "content": "platform reference",
            "score": 0.9,
        } for index in range(12)]}, 1)

    snapshot, _attempts = CAPTURE.capture_plan(
        _base(), _plan(), call_tavily,
        lambda rows, **_kwargs: rows,
        lambda value: str(value),
        "2026-07-23T00:00:00Z",
    )
    assert len(snapshot["sources"]) == 8


def test_merge_batches_requires_exact_disjoint_plan_coverage(tmp_path):
    plan_path = tmp_path / "plan.jsonl"
    left_path = tmp_path / "left.jsonl"
    right_path = tmp_path / "right.jsonl"
    output_path = tmp_path / "merged.jsonl"
    manifest_path = tmp_path / "manifest.json"
    first = _plan()
    second = dict(first, snapshot_id="web-snapshot-test-002-q1")
    plan_path.write_text("\n".join(json.dumps(row) for row in (first, second)) + "\n", encoding="utf-8")
    base = _base() | {"capture_status": "success", "policy_precheck": "fail", "request_count": 1}
    left_path.write_text(json.dumps(base | {"sources": [], "preferred_source_count": 0}) + "\n", encoding="utf-8")
    right = dict(base, snapshot_id="web-snapshot-test-002-q1", sources=[], preferred_source_count=0)
    right_path.write_text(json.dumps(right) + "\n", encoding="utf-8")
    report = MERGE.merge_batches([left_path, right_path], plan_path, output_path, manifest_path)
    assert report["snapshot_count"] == 2
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 2
