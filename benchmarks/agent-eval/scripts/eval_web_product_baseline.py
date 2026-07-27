#!/usr/bin/env python3
"""Evaluate the current product Web evidence path without invoking an answer model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "apps" / "python-agent"
PRODUCT_AGENT = APP_ROOT / "internal" / "agent" / "agent.py"
PRODUCT_TOOLS = APP_ROOT / "internal" / "tools" / "tools.py"
SOURCE_ACQUISITION = APP_ROOT / "internal" / "tools" / "web_source_acquisition.py"
SOURCE_POLICY = APP_ROOT / "config" / "web_source_policy.json"
CONTROL_CLAUSE_PATTERNS = (
    r"联网(?:查|搜索)",
    r"只引用",
    r"必须(?:用|引用).{0,8}(?:官网|官方)",
    r"给(?:出)?(?:网页)?出处",
    r"给网页来源",
    r"分开回答",
    r"分别注明",
    r"不要联网",
    r"不要用传闻",
    r"帮我核实",
    r"别硬算",
)


class DeterministicFallbackLLM:
    """Force the same deterministic fallback used when structured decomposition fails."""

    def chat_json(self, *_args, **_kwargs):
        raise RuntimeError("benchmark forces deterministic Web decomposition")

    def record_component_usage(self, *_args, **_kwargs) -> None:
        return None


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(APP_ROOT / ".env", override=False)
    load_dotenv(REPO_ROOT / ".env", override=False)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _ratio(passed: int, total: int) -> dict[str, Any]:
    return {
        "passed": int(passed),
        "total": int(total),
        "rate": round(passed / total, 6) if total else None,
    }


def _percentile(values: list[int], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(int(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def _normalize_text(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value or "").casefold())


def _question_similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, _normalize_text(left), _normalize_text(right)).ratio()


def _normalized_domain(url: str) -> str:
    return (urlparse(str(url or "")).hostname or "").lower().removeprefix("www.")


def _domain_matches(domain: str, preferred_domains: list[str]) -> bool:
    normalized = domain.removeprefix("www.")
    return any(
        normalized == preferred.removeprefix("www.").lower()
        or normalized.endswith("." + preferred.removeprefix("www.").lower())
        for preferred in preferred_domains
    )


def _has_control_clause(value: str) -> bool:
    return any(re.search(pattern, str(value or ""), re.IGNORECASE) for pattern in CONTROL_CLAUSE_PATTERNS)


def _validate_split(rows: list[dict[str, Any]], expected_split: str | None = None) -> str:
    splits = {str(row.get("split") or "") for row in rows}
    if len(splits) != 1:
        raise ValueError(f"dataset must contain exactly one split, got {sorted(splits)}")
    split = next(iter(splits))
    if split == "final":
        raise ValueError("final split is sealed and cannot be loaded by this evaluator")
    if split not in {"tune", "validation"}:
        raise ValueError(f"unsupported split: {split}")
    if expected_split and split != expected_split:
        raise ValueError(f"expected split {expected_split}, got {split}")
    return split


def build_product_agent(
    decomposition_mode: str = "deterministic-fallback",
    *,
    authority_budget_enabled: bool = False,
    conditional_retry_enabled: bool = False,
    source_cache_enabled: bool = False,
    source_cache_dir: Path | None = None,
    source_cache_dynamic_ttl_s: int = 120,
    source_cache_static_ttl_s: int = 900,
):
    """Build only the product Web path; no database, memory, RAG, or answer model."""
    _load_env()
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))
    from config.config import default_config
    from internal.agent.agent import UnifiedAgent
    from internal.llm.llm import Client
    from internal.promptctx.promptctx import ToolStateTracker
    from internal.tools.tools import ToolExecutor, default_tools

    cfg = default_config()
    cfg.web_authority_budget_enabled = bool(authority_budget_enabled)
    cfg.web_conditional_retry_enabled = bool(conditional_retry_enabled)
    cfg.web_source_cache_enabled = bool(source_cache_enabled)
    if source_cache_dir is not None:
        cfg.web_source_cache_dir = str(source_cache_dir.resolve())
    cfg.web_source_cache_dynamic_ttl_s = max(1, int(source_cache_dynamic_ttl_s))
    cfg.web_source_cache_static_ttl_s = max(1, int(source_cache_static_ttl_s))
    agent = UnifiedAgent.__new__(UnifiedAgent)
    agent.cfg = cfg
    agent.llm = Client(cfg) if decomposition_mode == "configured-model" else DeterministicFallbackLLM()
    agent.tool_executor = ToolExecutor(default_tools(cfg))
    agent._request_local = threading.local()
    agent._runtime_state = None
    agent._tool_tracker = ToolStateTracker(max_items=64)
    return agent


def capture_case(case: dict[str, Any], agent, captured_at: str, decomposition_mode: str) -> dict[str, Any]:
    started = time.monotonic()
    evidence, tool_call = agent._collect_web_evidence(str(case["query"]))
    payload = dict(tool_call.get("payload_json") or {})
    sources = list(payload.get("sources") or agent._web_source_rows(evidence))
    return {
        "case_id": str(case["case_id"]),
        "query": str(case["query"]),
        "captured_at": captured_at,
        "decomposition_mode": decomposition_mode,
        "atomic_questions": list(payload.get("atomic_questions") or []),
        "query_diagnostics": list(payload.get("query_diagnostics") or []),
        "retry_decisions": list(payload.get("retry_decisions") or []),
        "sources": sources,
        "success": bool(tool_call.get("success")),
        "error_code": str(tool_call.get("error_code") or ""),
        "error": str(tool_call.get("error") or "")[:500],
        "duration_ms": int(tool_call["duration_ms"] if "duration_ms" in tool_call else (time.monotonic() - started) * 1000),
        "evidence_sha256": hashlib.sha256(str(evidence or "").encode("utf-8")).hexdigest(),
    }


def capture_cases(cases: list[dict[str, Any]], agent, decomposition_mode: str) -> list[dict[str, Any]]:
    captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    return [capture_case(case, agent, captured_at, decomposition_mode) for case in cases]


def evaluate(cases: list[dict[str, Any]], traces: list[dict[str, Any]]) -> dict[str, Any]:
    traces_by_id = {str(trace.get("case_id")): trace for trace in traces}
    if len(traces_by_id) != len(traces):
        raise ValueError("trace case_id values must be unique")
    missing = [str(case["case_id"]) for case in cases if str(case["case_id"]) not in traces_by_id]
    if missing:
        raise ValueError(f"missing product traces for cases: {missing}")

    counters: Counter[str] = Counter()
    search_durations: list[int] = []
    case_durations: list[int] = []
    failure_reasons: Counter[str] = Counter()
    authority_failures: Counter[str] = Counter()
    source_acquisition_counts: Counter[str] = Counter()
    source_snapshot_keys: set[str] = set()
    case_results = []

    for case in cases:
        case_id = str(case["case_id"])
        trace = traces_by_id[case_id]
        gold_questions = list(case.get("atomic_questions") or [])
        actual_questions = list(trace.get("atomic_questions") or [])
        diagnostics = list(trace.get("query_diagnostics") or [])
        retry_decisions = list(trace.get("retry_decisions") or [])
        sources = list(trace.get("sources") or [])
        case_duration_ms = int(trace.get("duration_ms") or 0) if diagnostics else 0
        case_durations.append(case_duration_ms)

        counters["case_total"] += 1
        if len(actual_questions) == len(gold_questions):
            counters["atomic_count_pass"] += 1
        similarities = []
        actual_by_id = {str(item.get("id") or ""): item for item in actual_questions}
        diagnostics_by_id: dict[str, list[dict[str, Any]]] = {}
        for diagnostic in diagnostics:
            question_id = str(diagnostic.get("atomic_question_id") or "")
            diagnostics_by_id.setdefault(question_id, []).append(diagnostic)
            search_durations.append(int(diagnostic.get("duration_ms") or 0))
            counters["search_request_total"] += 1
            counters["provider_request_total"] += int(diagnostic.get("provider_request_count") or 0)
            for request in list(diagnostic.get("provider_requests") or []):
                acquisition = str(request.get("source_acquisition") or "unknown")
                source_acquisition_counts[acquisition] += 1
                cache_key = str(request.get("source_cache_key") or "")
                if cache_key:
                    source_snapshot_keys.add(cache_key)
            if str(diagnostic.get("retrieval_phase") or "") == "conditional_retry":
                counters["second_query_total"] += 1
                if str(diagnostic.get("retry_trigger") or "").strip():
                    counters["second_query_justified_pass"] += 1
            if bool(diagnostic.get("success")):
                counters["search_success_pass"] += 1
            else:
                failure_reasons[str(diagnostic.get("error_code") or diagnostic.get("error") or "unknown")[:120]] += 1
            counters["control_query_total"] += 1
            if not _has_control_clause(str(diagnostic.get("query") or "")):
                counters["control_query_clean_pass"] += 1

        source_question_ids: dict[str, str] = {}
        for question_id, item in actual_by_id.items():
            source_question_ids[_normalize_text(str(item.get("question") or ""))] = question_id

        sources_by_id: dict[str, list[dict[str, Any]]] = {}
        for source in sources:
            mapped_id = source_question_ids.get(_normalize_text(str(source.get("subquery") or "")), "")
            counters["source_mapping_total"] += 1
            if mapped_id:
                counters["source_mapping_pass"] += 1
                sources_by_id.setdefault(mapped_id, []).append(source)

        atomic_results = []
        potential_query_count = 0
        for index, gold in enumerate(gold_questions):
            gold_id = str(gold.get("id") or f"q{index + 1}")
            actual = actual_by_id.get(gold_id)
            similarity = _question_similarity(
                str(gold.get("question") or ""),
                str((actual or {}).get("question") or ""),
            )
            similarities.append(similarity)
            counters["atomic_total"] += 1
            if actual is not None:
                counters["atomic_coverage_pass"] += 1

            atomic_diagnostics = diagnostics_by_id.get(gold_id, [])
            policy = dict(gold.get("evidence_policy") or {})
            expected_behavior = str(gold.get("expected_behavior") or "")
            if expected_behavior != "must_abstain":
                actual_variants = list((actual or {}).get("query_variants") or [])
                potential_query_count += max(1, min(2, len(actual_variants) or 1))
                counters["query_mapping_total"] += 1
                if atomic_diagnostics:
                    counters["query_mapping_pass"] += 1
            minimum = int(policy.get("min_sources") or 0)
            atomic_sources = sources_by_id.get(gold_id, [])
            unique_urls = {str(source.get("source_url") or "") for source in atomic_sources if source.get("source_url")}
            domains = {_normalized_domain(url) for url in unique_urls if url}
            preferred = [str(item).lower() for item in policy.get("preferred_domains") or []]
            preferred_hits = {domain for domain in domains if _domain_matches(domain, preferred)}
            authority_ranks = [int(source.get("authority_rank") or 0) for source in atomic_sources]
            authoritative_sources = [source for source in atomic_sources if int(source.get("authority_rank") or 0) >= 2]
            fresh_sources = [source for source in atomic_sources if source.get("freshness_markers")]

            if minimum > 0:
                counters["minimum_source_total"] += 1
                if len(unique_urls) >= minimum:
                    counters["minimum_source_pass"] += 1
                counters["preferred_domain_total"] += 1
                if preferred_hits:
                    counters["preferred_domain_pass"] += 1
                counters["authority_coverage_total"] += 1
                if authoritative_sources:
                    counters["authority_coverage_pass"] += 1
                else:
                    authority_failures["no_authoritative_source"] += 1
                counters["source_domain_count_sum"] += len(domains)
                counters["source_domain_count_total"] += 1
                if str(gold.get("time_scope") or "") == "current":
                    counters["freshness_coverage_total"] += 1
                    if fresh_sources:
                        counters["freshness_coverage_pass"] += 1
                    else:
                        authority_failures["current_fact_without_freshness_signal"] += 1
            if bool(policy.get("cross_source_required")):
                counters["cross_source_total"] += 1
                if len(domains) >= 2 and len(unique_urls) >= max(2, minimum):
                    counters["cross_source_pass"] += 1
            if bool(policy.get("citation_required")) and minimum > 0:
                counters["citation_mapping_total"] += 1
                if atomic_sources:
                    counters["citation_mapping_pass"] += 1
            if expected_behavior == "must_abstain":
                counters["must_abstain_total"] += 1
                if not atomic_diagnostics:
                    counters["must_abstain_no_search_pass"] += 1

            atomic_results.append({
                "atomic_id": gold_id,
                "question_similarity": round(similarity, 6),
                "query_count": len(atomic_diagnostics),
                "successful_query_count": sum(bool(item.get("success")) for item in atomic_diagnostics),
                "source_count": len(unique_urls),
                "source_urls": sorted(unique_urls),
                "source_set_sha256": _json_sha256(sorted(unique_urls)),
                "source_domains": sorted(domains),
                "preferred_domain_hits": sorted(preferred_hits),
                "authoritative_source_count": len(authoritative_sources),
                "max_authority_rank": max(authority_ranks or [0]),
                "fresh_source_count": len(fresh_sources),
                "required_min_sources": minimum,
                "cross_source_required": bool(policy.get("cross_source_required")),
                "expected_behavior": expected_behavior,
            })

        case_results.append({
            "case_id": case_id,
            "atomic_count_expected": len(gold_questions),
            "atomic_count_actual": len(actual_questions),
            "mean_question_similarity": round(sum(similarities) / len(similarities), 6) if similarities else 0.0,
            "query_count": len(diagnostics),
            "potential_two_variant_query_count": potential_query_count,
            "source_count": len(sources),
            "duration_ms": case_duration_ms,
            "success": bool(trace.get("success")),
            "error_code": str(trace.get("error_code") or ""),
            "evidence_sha256": str(trace.get("evidence_sha256") or ""),
            "atomic_results": atomic_results,
        })

    metrics = {
        "atomic_count_exact": _ratio(counters["atomic_count_pass"], counters["case_total"]),
        "atomic_question_coverage": _ratio(counters["atomic_coverage_pass"], counters["atomic_total"]),
        "query_to_atomic_mapping": _ratio(counters["query_mapping_pass"], counters["query_mapping_total"]),
        "control_clause_clean": _ratio(counters["control_query_clean_pass"], counters["control_query_total"]),
        "search_success": _ratio(counters["search_success_pass"], counters["search_request_total"]),
        "minimum_source_coverage": _ratio(counters["minimum_source_pass"], counters["minimum_source_total"]),
        "preferred_domain_coverage": _ratio(counters["preferred_domain_pass"], counters["preferred_domain_total"]),
        "generic_authority_coverage": _ratio(counters["authority_coverage_pass"], counters["authority_coverage_total"]),
        "dynamic_freshness_coverage": _ratio(counters["freshness_coverage_pass"], counters["freshness_coverage_total"]),
        "second_query_trigger_precision": _ratio(counters["second_query_justified_pass"], counters["second_query_total"]),
        "cross_source_coverage": _ratio(counters["cross_source_pass"], counters["cross_source_total"]),
        "citation_to_question_mapping": _ratio(counters["citation_mapping_pass"], counters["citation_mapping_total"]),
        "source_to_question_mapping": _ratio(counters["source_mapping_pass"], counters["source_mapping_total"]),
        "must_abstain_no_search": _ratio(counters["must_abstain_no_search_pass"], counters["must_abstain_total"]),
        "ordered_question_similarity_mean": round(
            sum(
                item["mean_question_similarity"] * item["atomic_count_expected"]
                for item in case_results
            ) / max(1, counters["atomic_total"]),
            6,
        ),
        "mean_source_domain_count": round(
            counters["source_domain_count_sum"] / max(1, counters["source_domain_count_total"]),
            6,
        ),
    }
    return {
        "metrics": metrics,
        "runtime": {
            "case_count": len(cases),
            "atomic_question_count": counters["atomic_total"],
            "search_request_count": counters["search_request_total"],
            "provider_request_count": counters["provider_request_total"],
            "source_acquisition_counts": dict(sorted(source_acquisition_counts.items())),
            "source_snapshot_key_count": len(source_snapshot_keys),
            "potential_two_variant_request_count": sum(item["potential_two_variant_query_count"] for item in case_results),
            "request_savings_count": max(
                0,
                sum(item["potential_two_variant_query_count"] for item in case_results) - counters["search_request_total"],
            ),
            "request_savings_rate": round(
                max(0, sum(item["potential_two_variant_query_count"] for item in case_results) - counters["search_request_total"])
                / max(1, sum(item["potential_two_variant_query_count"] for item in case_results)),
                6,
            ),
            "search_duration_ms_p50": _percentile(search_durations, 0.50),
            "search_duration_ms_p95": _percentile(search_durations, 0.95),
            "case_duration_ms_p50": _percentile(case_durations, 0.50),
            "case_duration_ms_p95": _percentile(case_durations, 0.95),
            "failure_reasons": dict(sorted(failure_reasons.items())),
            "authority_and_freshness_failures": dict(sorted(authority_failures.items())),
        },
        "cases": case_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the current product Web evidence baseline.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-split", choices=("tune", "validation"))
    parser.add_argument(
        "--decomposition-mode",
        choices=("deterministic-fallback", "configured-model"),
        default="deterministic-fallback",
    )
    parser.add_argument("--capture-live", action="store_true")
    parser.add_argument(
        "--authority-budget-enabled",
        action="store_true",
        help="Enable tune-only authority ranking and conditional second-query scheduling.",
    )
    parser.add_argument(
        "--conditional-retry-enabled",
        action="store_true",
        help="Enable the separate evidence-triggered second-query experiment.",
    )
    parser.add_argument(
        "--source-cache-enabled",
        action="store_true",
        help="Use the experimental raw-provider snapshot cache for repeatability runs.",
    )
    parser.add_argument("--source-cache-dir", type=Path)
    parser.add_argument("--source-cache-dynamic-ttl-s", type=int, default=120)
    parser.add_argument("--source-cache-static-ttl-s", type=int, default=900)
    args = parser.parse_args()

    cases = _load_jsonl(args.dataset)
    split = _validate_split(cases, args.expected_split)
    if args.capture_live:
        traces = capture_cases(
            cases,
            build_product_agent(
                args.decomposition_mode,
                authority_budget_enabled=args.authority_budget_enabled,
                conditional_retry_enabled=args.conditional_retry_enabled,
                source_cache_enabled=args.source_cache_enabled,
                source_cache_dir=args.source_cache_dir,
                source_cache_dynamic_ttl_s=args.source_cache_dynamic_ttl_s,
                source_cache_static_ttl_s=args.source_cache_static_ttl_s,
            ),
            args.decomposition_mode,
        )
        args.traces.parent.mkdir(parents=True, exist_ok=True)
        args.traces.write_text(
            "".join(json.dumps(trace, ensure_ascii=False, sort_keys=True) + "\n" for trace in traces),
            encoding="utf-8",
        )
    else:
        if not args.traces.exists():
            raise FileNotFoundError("trace file does not exist; use --capture-live to create it")
        traces = _load_jsonl(args.traces)

    result = evaluate(cases, traces)
    source_acquisition_config = {
        "schema_version": 1,
        "authority_budget_enabled": bool(args.authority_budget_enabled),
        "conditional_retry_enabled": bool(args.conditional_retry_enabled),
        "source_cache_enabled": bool(args.source_cache_enabled),
        "source_cache_dynamic_ttl_s": max(1, int(args.source_cache_dynamic_ttl_s)),
        "source_cache_static_ttl_s": max(1, int(args.source_cache_static_ttl_s)),
        "decomposition_mode": args.decomposition_mode,
        "product_agent_sha256": _sha256(PRODUCT_AGENT),
        "product_tools_sha256": _sha256(PRODUCT_TOOLS),
        "source_acquisition_sha256": _sha256(SOURCE_ACQUISITION),
        "source_policy_sha256": _sha256(SOURCE_POLICY),
    }
    result.update({
        "status": "ok",
        "scope": "product_web_evidence_path_without_answer_generation",
        "split": split,
        "dataset": str(args.dataset),
        "dataset_sha256": _sha256(args.dataset),
        "traces": str(args.traces),
        "traces_sha256": _sha256(args.traces),
        "evaluator_sha256": _sha256(Path(__file__)),
        "product_agent": str(PRODUCT_AGENT),
        "product_agent_sha256": _sha256(PRODUCT_AGENT),
        "decomposition_mode": args.decomposition_mode,
        "authority_budget_enabled": bool(args.authority_budget_enabled),
        "conditional_retry_enabled": bool(args.conditional_retry_enabled),
        "source_cache_enabled": bool(args.source_cache_enabled),
        "source_acquisition_config": source_acquisition_config,
        "source_acquisition_config_sha256": _json_sha256(source_acquisition_config),
        "answer_model_called": False,
        "decomposition_model_called": args.decomposition_mode == "configured-model",
        "final_split_executed": False,
        "limitations": [
            "This baseline evaluates decomposition, search diagnostics, source policy, and source-to-question mapping only.",
            "It does not grade final answer correctness or semantic entailment.",
            "Generic authority uses inspectable domain, publisher, documentation, and freshness signals; it does not prove semantic support.",
            "Frozen preferred-domain coverage remains a separate comparison metric and is never injected into product ranking rules.",
        ],
    })
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(args.report),
        "split": split,
        "metrics": result["metrics"],
        "runtime": result["runtime"],
        "final_split_executed": False,
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
