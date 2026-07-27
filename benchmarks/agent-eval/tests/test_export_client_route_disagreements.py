from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_client_route_disagreements.py"
SPEC = importlib.util.spec_from_file_location("export_client_route_disagreements", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _state(query: str, *, query_sha256: str = ""):
    fingerprint = query_sha256 or hashlib.sha256(query.encode("utf-8")).hexdigest()
    return {
        "user_id": "private-owner-id",
        "task_id": "private-task-id",
        "response": {"query": query, "answer": "private answer"},
        "intent_shadow": {
            "query_sha256": fingerprint,
            "query_chars": len(query),
            "request_context": {
                "use_web": True,
                "selected_tool_count": 0,
                "untrusted_extra": "private request text",
            },
            "actual_mode": "web",
            "actual_routes": ["web"],
            "effective_planned_routes": ["web"],
            "route_comparison": "match",
            "context_conflicts": [],
            "hybrid_shadow": {
                "status": "completed",
                "query_sha256": fingerprint,
                "effective_planned_routes": ["web", "chat"],
                "actual_routes": ["web"],
                "route_comparison": "partial",
                "planned_route_coverage": 0.5,
                "intents": [
                    {"id": "i1", "route": "web", "dependencies": [], "constraints": []},
                    {"id": "i2", "route": "chat", "dependencies": ["i1"], "constraints": []},
                ],
                "plan_sha256": "plan-hash",
                "prompt_sha256": "prompt-hash",
            },
        },
    }


def test_private_query_redaction_removes_common_credentials_and_pii():
    value = MODULE.redact_private_query(
        "联系 test@example.com 或 13800138000，读 /Users/alice/private/a.pdf，"
        "再访问 https://example.com/path?token=x，api_key=secret-value"
    )
    assert "test@example.com" not in value
    assert "13800138000" not in value
    assert "/Users/alice" not in value
    assert "https://example.com" not in value
    assert "secret-value" not in value
    assert all(marker in value for marker in ("<email>", "<phone>", "<path>", "<url>"))


def test_candidate_contains_only_review_fields_and_redacted_query():
    query = "联网比较资料后发到 test@example.com"
    candidate = MODULE.build_candidate(
        _state(query),
        created_at="2026-07-26T10:30:00Z",
        include_redacted_query=True,
    )
    rendered = repr(candidate)
    assert candidate["review"]["status"] == "needs_human_review"
    assert candidate["query_export_status"] == "redacted"
    assert "test@example.com" not in rendered
    assert "private-owner-id" not in rendered
    assert "private-task-id" not in rendered
    assert "private answer" not in rendered
    assert "private request text" not in rendered
    assert candidate["hybrid_observation"]["route_comparison"] == "partial"
    assert candidate["final_split_executed"] is False


def test_query_is_omitted_when_snapshot_text_does_not_match_fingerprint():
    candidate = MODULE.build_candidate(
        _state("原始问题", query_sha256=hashlib.sha256("另一个问题".encode("utf-8")).hexdigest()),
        include_redacted_query=True,
    )
    assert candidate["query_export_status"] == "omitted_hash_mismatch"
    assert "query_redacted" not in candidate


def test_inventory_keeps_the_denominator_and_terminal_statuses():
    matching = _state("第一条")
    matching["intent_shadow"]["hybrid_shadow"]["route_comparison"] = "match"
    interrupted = _state("第二条")
    interrupted["intent_shadow"]["hybrid_shadow"]["status"] = "service_interrupted"
    interrupted["intent_shadow"]["hybrid_shadow"].pop("route_comparison")

    inventory = MODULE.build_inventory([
        (_state("第三条"), "2026-07-26"),
        (matching, "2026-07-26"),
        (interrupted, "2026-07-26"),
    ])

    assert inventory["shadow_trace_count"] == 3
    assert inventory["natural_shadow_trace_count"] == 3
    assert inventory["controlled_trace_count"] == 0
    assert inventory["status_counts"] == {"completed": 2, "service_interrupted": 1}
    assert inventory["natural_status_counts"] == {"completed": 2, "service_interrupted": 1}
    assert inventory["completed_comparison_counts"] == {"match": 1, "partial": 1}
    assert inventory["all_completed_comparison_counts"] == {"match": 1, "partial": 1}
    assert inventory["raw_collectable_disagreement_count"] == 1
    assert inventory["excluded_known_regression_trace_count"] == 0
    assert inventory["collectable_disagreement_count"] == 1
    assert inventory["disagreement_rate"] == 0.5
    assert inventory["raw_disagreement_rate"] == 0.5


def test_frozen_resolved_private_hashes_are_loaded_for_deduplication(tmp_path):
    resolved_hash = hashlib.sha256(b"resolved").hexdigest()
    pending_hash = hashlib.sha256(b"pending").hexdigest()
    (tmp_path / "historical_manifest.json").write_text(json.dumps({
        "status": "frozen_private_regression",
        "cases": [
            {
                "query_sha256": resolved_hash,
                "adjudication": {"status": "resolved"},
            },
            {
                "query_sha256": pending_hash,
                "adjudication": {"status": "needs_human_review"},
            },
        ],
    }), encoding="utf-8")
    (tmp_path / "draft_manifest.json").write_text(json.dumps({
        "status": "draft",
        "cases": [{
            "query_sha256": pending_hash,
            "adjudication": {"status": "resolved"},
        }],
    }), encoding="utf-8")

    assert MODULE._resolved_private_query_hashes(tmp_path) == {resolved_hash}


def test_known_private_regression_is_not_exported_as_a_new_disagreement():
    row = _state("already resolved")
    query_hash = row["intent_shadow"]["query_sha256"]
    rows = [(row, "2026-07-26")]

    inventory = MODULE.build_inventory(rows, excluded_query_hashes={query_hash})
    candidates = MODULE.build_candidates(rows, excluded_query_hashes={query_hash})

    assert inventory["raw_collectable_disagreement_count"] == 1
    assert inventory["excluded_known_regression_trace_count"] == 1
    assert inventory["collectable_disagreement_count"] == 0
    assert inventory["disagreement_rate"] == 0.0
    assert candidates == []
    assert MODULE._export_status(inventory, candidates) == "no_new_disagreements_observed"


def test_controlled_replays_do_not_count_as_natural_traces_or_candidates():
    controlled = _state("controlled replay")
    task_id = controlled["task_id"]
    rows = [(controlled, "2026-07-26")]

    inventory = MODULE.build_inventory(rows, excluded_task_ids={task_id})
    candidates = MODULE.build_candidates(rows, excluded_task_ids={task_id})

    assert inventory["shadow_trace_count"] == 1
    assert inventory["natural_shadow_trace_count"] == 0
    assert inventory["controlled_trace_count"] == 1
    assert inventory["controlled_collectable_disagreement_count"] == 1
    assert inventory["collectable_disagreement_count"] == 0
    assert inventory["disagreement_rate"] is None
    assert candidates == []
    assert MODULE._export_status(inventory, candidates) == "awaiting_real_traces"


def test_controlled_task_ids_load_only_from_frozen_non_natural_manifests(tmp_path):
    (tmp_path / "controlled_manifest.json").write_text(json.dumps({
        "status": "frozen_private_regression",
        "natural_user_feedback": False,
        "cases": [{
            "original_failure": {"task_id": "task_controlled_1"},
            "post_fix_replay": {"task_id": "task_controlled_2"},
        }],
    }), encoding="utf-8")
    (tmp_path / "natural_manifest.json").write_text(json.dumps({
        "status": "frozen_private_regression",
        "natural_user_feedback": True,
        "policy": {"eligible_as_natural_trace": True},
        "cases": [{"task_id": "task_natural"}],
    }), encoding="utf-8")
    (tmp_path / "draft_manifest.json").write_text(json.dumps({
        "status": "draft",
        "natural_user_feedback": False,
        "cases": [{"task_id": "task_draft"}],
    }), encoding="utf-8")

    assert MODULE._controlled_private_task_ids(tmp_path) == {
        "task_controlled_1",
        "task_controlled_2",
    }


def test_export_refuses_paths_outside_git_ignored_private_root(tmp_path):
    with pytest.raises(ValueError, match="must stay under"):
        MODULE._private_output(tmp_path / "route-data.jsonl")
