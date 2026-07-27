from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests


APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from config.config import default_config
from internal.agent.agent import UnifiedAgent
from internal.promptctx.promptctx import ToolStateTracker
from internal.tools.tools import ToolExecutor, default_tools, search_web_tool
from internal.tools.web_source_acquisition import WebSourceSnapshotCache


def _cache(root: str, *, dynamic_ttl_s: int = 30, static_ttl_s: int = 300):
    return WebSourceSnapshotCache(
        root,
        dynamic_ttl_s=dynamic_ttl_s,
        static_ttl_s=static_ttl_s,
    )


def _cache_config(root: str, *, enabled: bool = True):
    return SimpleNamespace(
        search_api_keys=["secret-key-slot-a"],
        search_api_key="",
        search_api_url="https://api.tavily.com/search",
        web_authority_budget_enabled=False,
        web_source_cache_enabled=enabled,
        web_source_cache_dir=root,
        web_source_cache_dynamic_ttl_s=30,
        web_source_cache_static_ttl_s=300,
    )


def _provider_response():
    return {
        "answer": "generated text must not be cached",
        "results": [{
            "title": "Example release record",
            "url": "https://docs.example.org/releases/current",
            "content": "Example current release status",
            "score": 0.91,
        }],
    }


def test_snapshot_round_trip_strips_endpoint_secrets_and_generated_answer():
    with tempfile.TemporaryDirectory() as tmp:
        cache = _cache(tmp)
        endpoint = "https://user:password@api.example.test/search?token=endpoint-secret"
        payload = {"query": "Example current release", "include_answer": False}

        stored = cache.store(
            "tavily",
            endpoint,
            payload,
            _provider_response(),
            dynamic=True,
            now=1_000,
        )
        lookup = cache.lookup("tavily", endpoint, payload, now=1_001)

        assert stored["source_acquisition"] == "live_snapshot"
        assert lookup.provenance["source_acquisition"] == "cache_snapshot"
        assert lookup.provenance["http_request_count"] == 0
        assert lookup.response == {"results": _provider_response()["results"]}
        snapshot_text = next(Path(tmp).rglob("*.json")).read_text(encoding="utf-8")
        assert "generated text must not be cached" not in snapshot_text
        assert "password" not in snapshot_text
        assert "endpoint-secret" not in snapshot_text


def test_snapshot_ttl_and_integrity_fail_closed():
    with tempfile.TemporaryDirectory() as tmp:
        cache = _cache(tmp, dynamic_ttl_s=5)
        payload = {"query": "current status"}
        cache.store("tavily", "https://api.example.test/search", payload, _provider_response(), dynamic=True, now=100)

        expired = cache.lookup("tavily", "https://api.example.test/search", payload, now=106)
        assert expired.response is None
        assert expired.provenance["source_cache_reason"] == "expired"

        cache.store("tavily", "https://api.example.test/search", payload, _provider_response(), dynamic=True, now=200)
        snapshot_path = next(Path(tmp).rglob("*.json"))
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        snapshot["response"]["results"][0]["content"] = "tampered"
        snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")

        invalid = cache.lookup("tavily", "https://api.example.test/search", payload, now=201)
        assert invalid.response is None
        assert invalid.provenance["source_cache_reason"] == "invalid_snapshot"


def test_stable_request_identity_replays_snapshot_across_query_rewrites():
    with tempfile.TemporaryDirectory() as tmp:
        cache = _cache(tmp)
        endpoint = "https://api.example.test/search"
        first_payload = {
            "query": "Docker Compose depends_on health condition",
            "search_depth": "basic",
            "include_answer": False,
            "max_results": 6,
        }
        rewritten_payload = {
            **first_payload,
            "query": "Docker Compose depends_on condition service_healthy semantics",
        }

        stored = cache.store(
            "tavily",
            endpoint,
            first_payload,
            _provider_response(),
            dynamic=False,
            request_identity="stable-atomic-question",
            now=1_000,
        )
        replay = cache.lookup(
            "tavily",
            endpoint,
            rewritten_payload,
            request_identity="stable-atomic-question",
            now=1_001,
        )
        ordinary_lookup = cache.lookup(
            "tavily",
            endpoint,
            rewritten_payload,
            now=1_001,
        )

        assert replay.response == {"results": _provider_response()["results"]}
        assert replay.provenance["source_cache_key"] == stored["source_cache_key"]
        assert replay.provenance["source_replay_request_changed"] is True
        assert ordinary_lookup.response is None


def test_search_cache_reuses_raw_candidates_and_counts_only_real_http_requests():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cache_config(tmp)
        args = {
            "query": "Example current release status",
            "max_results": "1",
            "allow_advanced": "false",
        }
        with patch("internal.tools.tools._call_tavily", return_value=_provider_response()) as provider:
            first = search_web_tool(args, cfg)
            second = search_web_tool(args, cfg)

        assert provider.call_count == 1
        assert first.payload_json["provider_request_count"] == 1
        assert second.payload_json["provider_request_count"] == 0
        assert first.payload_json["results"] == second.payload_json["results"]
        assert first.payload_json["provider_requests"][0]["source_acquisition"] == "live_snapshot"
        assert second.payload_json["provider_requests"][0]["source_acquisition"] == "cache_snapshot"
        assert second.payload_json["provider_requests"][0]["source_snapshot_sha256"]
        cache_text = "\n".join(path.read_text(encoding="utf-8") for path in Path(tmp).rglob("*.json"))
        assert "secret-key-slot-a" not in cache_text


def test_search_cache_identity_exposes_rewritten_query_replay_in_trace():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cache_config(tmp)
        common = {
            "max_results": "1",
            "allow_advanced": "false",
            "cache_identity": "stable-search-phase",
        }
        with patch("internal.tools.tools._call_tavily", return_value=_provider_response()) as provider:
            first = search_web_tool({
                **common,
                "query": "Example current release status",
            }, cfg)
            replay = search_web_tool({
                **common,
                "query": "Example latest release status",
            }, cfg)

        assert provider.call_count == 1
        assert first.payload_json["provider_request_count"] == 1
        assert replay.payload_json["provider_request_count"] == 0
        request = replay.payload_json["provider_requests"][0]
        assert request["source_acquisition"] == "cache_snapshot"
        assert request["source_replay_request_changed"] is True


def test_provider_failure_is_not_cached_and_next_call_can_recover():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cache_config(tmp)
        args = {
            "query": "Example current release status",
            "max_results": "1",
            "allow_advanced": "false",
        }
        with patch(
            "internal.tools.tools._call_tavily",
            side_effect=[requests.ConnectionError("offline"), _provider_response()],
        ) as provider:
            failed = search_web_tool(args, cfg)
            recovered = search_web_tool(args, cfg)

        assert provider.call_count == 2
        assert not failed.success
        assert recovered.success
        assert len(list(Path(tmp).rglob("*.json"))) == 1


def test_cache_storage_failure_falls_back_to_live_result():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cache_config(tmp)
        args = {
            "query": "Example current release status",
            "max_results": "1",
            "allow_advanced": "false",
        }
        with patch("internal.tools.tools._call_tavily", return_value=_provider_response()), patch.object(
            WebSourceSnapshotCache,
            "store",
            side_effect=OSError("read-only cache"),
        ):
            result = search_web_tool(args, cfg)

        assert result.success
        request = result.payload_json["provider_requests"][0]
        assert request["source_acquisition"] == "live_uncached"
        assert request["source_cache_reason"] == "cache_write_error"
        assert result.payload_json["provider_request_count"] == 1


def test_agent_trace_exposes_cache_provenance_without_changing_sources():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cache_config(tmp)
        cfg.web_authority_budget_enabled = True
        cfg.web_conditional_retry_enabled = False
        cfg.search_cost_per_request = 0.0
        agent = UnifiedAgent.__new__(UnifiedAgent)
        agent.cfg = cfg
        agent.llm = SimpleNamespace(
            chat_json=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("fallback")),
            record_component_usage=lambda *_args, **_kwargs: None,
        )
        agent.tool_executor = ToolExecutor(default_tools(cfg))
        agent._request_local = threading.local()
        agent._runtime_state = None
        agent._tool_tracker = ToolStateTracker(max_items=8)
        agent._current_runtime = lambda: None
        agent._record_tool_trace = lambda *_args, **_kwargs: None
        response = {
            "results": [
                {
                    "title": "Example release record",
                    "url": "https://docs.example.org/releases/current",
                    "content": "Example current release status",
                    "score": 0.91,
                },
                {
                    "title": "Example release notes",
                    "url": "https://docs.example.org/releases/notes",
                    "content": "Example current release notes",
                    "score": 0.89,
                },
            ],
        }

        with patch("internal.tools.tools._call_tavily", return_value=response) as provider:
            _first_evidence, first = agent._collect_web_evidence("What is the current Example release status?")
            _second_evidence, second = agent._collect_web_evidence("What is the current Example release status?")

        assert provider.call_count == 1
        assert first["payload_json"]["sources"] == second["payload_json"]["sources"]
        first_diag = first["payload_json"]["query_diagnostics"][0]
        second_diag = second["payload_json"]["query_diagnostics"][0]
        assert first_diag["provider_request_count"] == 1
        assert second_diag["provider_request_count"] == 0
        assert second_diag["source_cache_hit_count"] == 1
        assert second_diag["provider_requests"][0]["source_acquisition"] == "cache_snapshot"


def test_web_decomposition_is_deterministic_and_keeps_pronoun_query_first():
    calls = []
    query = "How does its depends_on health condition work in Docker Compose?"

    class FakeLLM:
        def chat_json(self, *_args, **kwargs):
            calls.append(kwargs)
            return json.dumps({
                "questions": [{
                    "subject": "Docker Compose",
                    "relation": "dependency_condition",
                    "event": "",
                    "time_scope": "unspecified",
                    "answer_type": "explanation",
                    "query_variants": [
                        "Docker Compose depends_on condition service_healthy semantics",
                    ],
                }],
            })

    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent.llm = FakeLLM()

    questions = agent._decompose_web_questions(query)

    assert calls[0]["temperature"] == 0.0
    assert questions[0]["decomposition"] == "structured_model"
    assert questions[0]["query_variants"][0] == query
    assert questions[0]["query_variants"][1].startswith("Docker Compose depends_on")


def test_source_cache_is_default_off_and_requires_explicit_opt_in():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cache_config(tmp, enabled=False)
        args = {
            "query": "Example current release status",
            "max_results": "1",
            "allow_advanced": "false",
        }
        with patch("internal.tools.tools._call_tavily", return_value=_provider_response()) as provider:
            first = search_web_tool(args, cfg)
            second = search_web_tool(args, cfg)

        assert provider.call_count == 2
        assert first.payload_json["provider_requests"][0]["source_acquisition"] == "live_uncached"
        assert second.payload_json["provider_requests"][0]["source_acquisition"] == "live_uncached"
        assert not list(Path(tmp).rglob("*.json"))

    env = {
        "AGI_WEB_SOURCE_CACHE_ENABLED": "true",
        "AGI_WEB_SOURCE_CACHE_DIR": "/tmp/agi-saber-source-cache-test",
        "AGI_WEB_SOURCE_CACHE_DYNAMIC_TTL_S": "45",
        "AGI_WEB_SOURCE_CACHE_STATIC_TTL_S": "600",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = default_config()
    assert cfg.web_source_cache_enabled
    assert cfg.web_source_cache_dynamic_ttl_s == 45
    assert cfg.web_source_cache_static_ttl_s == 600
