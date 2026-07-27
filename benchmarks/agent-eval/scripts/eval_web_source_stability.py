#!/usr/bin/env python3
"""Gate repeated Web source runs without reading a sealed final split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


STRICT_METRICS = (
    "atomic_count_exact",
    "atomic_question_coverage",
    "query_to_atomic_mapping",
    "control_clause_clean",
    "search_success",
    "minimum_source_coverage",
    "generic_authority_coverage",
    "dynamic_freshness_coverage",
    "cross_source_coverage",
    "citation_to_question_mapping",
    "source_to_question_mapping",
    "must_abstain_no_search",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_report(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"report must be a JSON object: {path}")
    return value


def _source_sets(report: dict[str, Any]) -> dict[tuple[str, str], set[str]]:
    result: dict[tuple[str, str], set[str]] = {}
    for case in list(report.get("cases") or []):
        case_id = str(case.get("case_id") or "")
        for atomic in list(case.get("atomic_results") or []):
            atomic_id = str(atomic.get("atomic_id") or "")
            key = (case_id, atomic_id)
            if not all(key) or key in result:
                raise ValueError(f"duplicate or empty source identity: {key}")
            result[key] = {str(url) for url in list(atomic.get("source_urls") or []) if str(url)}
    return result


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def evaluate_stability(
    reports: list[dict[str, Any]],
    *,
    min_runs: int = 3,
    max_case_p95_ms: int = 4_000,
    min_source_set_exact_rate: float = 1.0,
    max_provider_requests_first: int | None = None,
    max_provider_requests_replay: int | None = None,
) -> dict[str, Any]:
    blockers: list[str] = []
    if len(reports) < min_runs:
        blockers.append(f"run_count_below_minimum:{len(reports)}/{min_runs}")
    if not reports:
        return {
            "status": "fail",
            "run_count": 0,
            "blockers": blockers or ["no_reports"],
            "final_split_executed": False,
        }

    splits = {str(report.get("split") or "") for report in reports}
    dataset_hashes = {str(report.get("dataset_sha256") or "") for report in reports}
    config_hashes = {str(report.get("source_acquisition_config_sha256") or "") for report in reports}
    evaluator_hashes = {str(report.get("evaluator_sha256") or "") for report in reports}
    if "final" in splits or any(bool(report.get("final_split_executed")) for report in reports):
        blockers.append("sealed_final_report_is_forbidden")
    if len(splits) != 1 or not next(iter(splits), ""):
        blockers.append("split_mismatch")
    if len(dataset_hashes) != 1 or not next(iter(dataset_hashes), ""):
        blockers.append("dataset_sha256_mismatch")
    if len(config_hashes) != 1 or not next(iter(config_hashes), ""):
        blockers.append("source_acquisition_config_mismatch")
    if len(evaluator_hashes) != 1 or not next(iter(evaluator_hashes), ""):
        blockers.append("baseline_evaluator_sha256_mismatch")
    if any(not bool(report.get("source_cache_enabled")) for report in reports):
        blockers.append("source_cache_not_enabled_for_every_run")

    run_results: list[dict[str, Any]] = []
    source_sets_by_run: list[dict[tuple[str, str], set[str]]] = []
    for index, report in enumerate(reports):
        run_blockers: list[str] = []
        if str(report.get("status") or "") != "ok":
            run_blockers.append("baseline_report_status_not_ok")
        metrics = dict(report.get("metrics") or {})
        for metric_name in STRICT_METRICS:
            metric = dict(metrics.get(metric_name) or {})
            total = int(metric.get("total") or 0)
            rate = metric.get("rate")
            if total > 0 and float(rate if rate is not None else -1) < 1.0:
                run_blockers.append(f"metric_regression:{metric_name}")
        runtime = dict(report.get("runtime") or {})
        case_p95 = int(runtime.get("case_duration_ms_p95") or 0)
        provider_request_count = int(runtime.get("provider_request_count") or 0)
        if case_p95 > max_case_p95_ms:
            run_blockers.append(f"case_p95_exceeded:{case_p95}>{max_case_p95_ms}")
        provider_budget = max_provider_requests_first if index == 0 else max_provider_requests_replay
        if provider_budget is not None and provider_request_count > provider_budget:
            run_blockers.append(
                f"provider_request_budget_exceeded:{provider_request_count}>{provider_budget}"
            )
        if dict(runtime.get("failure_reasons") or {}):
            run_blockers.append("provider_or_search_failures_present")
        acquisitions = dict(runtime.get("source_acquisition_counts") or {})
        cache_hits = int(acquisitions.get("cache_snapshot") or 0)
        live_snapshots = int(acquisitions.get("live_snapshot") or 0)
        if index == 0 and live_snapshots <= 0:
            run_blockers.append("first_run_did_not_seed_live_snapshots")
        if index > 0 and cache_hits <= 0:
            run_blockers.append("cache_replay_missing_after_first_run")
        try:
            source_sets = _source_sets(report)
        except ValueError as exc:
            run_blockers.append(str(exc))
            source_sets = {}
        source_sets_by_run.append(source_sets)
        run_results.append({
            "run_index": index + 1,
            "case_p95_ms": case_p95,
            "provider_request_count": provider_request_count,
            "live_snapshot_count": live_snapshots,
            "cache_snapshot_count": cache_hits,
            "source_identity_count": len(source_sets),
            "blockers": run_blockers,
        })
        blockers.extend(f"run_{index + 1}:{item}" for item in run_blockers)

    baseline_sets = source_sets_by_run[0] if source_sets_by_run else {}
    comparisons: list[dict[str, Any]] = []
    exact_total = 0
    exact_pass = 0
    jaccard_values: list[float] = []
    for index, candidate_sets in enumerate(source_sets_by_run[1:], start=2):
        identities = sorted(set(baseline_sets) | set(candidate_sets))
        for identity in identities:
            exact_total += 1
            left = baseline_sets.get(identity, set())
            right = candidate_sets.get(identity, set())
            exact = left == right
            exact_pass += int(exact)
            jaccard = _jaccard(left, right)
            jaccard_values.append(jaccard)
            if not exact:
                comparisons.append({
                    "run_index": index,
                    "case_id": identity[0],
                    "atomic_id": identity[1],
                    "baseline_urls": sorted(left),
                    "candidate_urls": sorted(right),
                    "jaccard": round(jaccard, 6),
                })
    exact_rate = exact_pass / exact_total if exact_total else 1.0
    if exact_rate < min_source_set_exact_rate:
        blockers.append(
            f"source_set_exact_rate_below_gate:{exact_rate:.6f}<{min_source_set_exact_rate:.6f}"
        )

    return {
        "status": "pass" if not blockers else "fail",
        "run_count": len(reports),
        "minimum_run_count": min_runs,
        "split": next(iter(splits), "") if len(splits) == 1 else "mixed",
        "dataset_sha256": next(iter(dataset_hashes), "") if len(dataset_hashes) == 1 else "mixed",
        "source_acquisition_config_sha256": (
            next(iter(config_hashes), "") if len(config_hashes) == 1 else "mixed"
        ),
        "gates": {
            "max_case_p95_ms": max_case_p95_ms,
            "min_source_set_exact_rate": min_source_set_exact_rate,
            "max_provider_requests_first": max_provider_requests_first,
            "max_provider_requests_replay": max_provider_requests_replay,
            "strict_metrics": list(STRICT_METRICS),
        },
        "source_stability": {
            "exact_pass": exact_pass,
            "exact_total": exact_total,
            "exact_rate": round(exact_rate, 6),
            "mean_jaccard": round(sum(jaccard_values) / len(jaccard_values), 6) if jaccard_values else 1.0,
            "drift": comparisons,
        },
        "runs": run_results,
        "blockers": blockers,
        "final_split_executed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate repeatability across Web baseline reports.")
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-runs", type=int, default=3)
    parser.add_argument("--max-case-p95-ms", type=int, default=4_000)
    parser.add_argument("--min-source-set-exact-rate", type=float, default=1.0)
    parser.add_argument("--max-provider-requests-first", type=int)
    parser.add_argument("--max-provider-requests-replay", type=int)
    args = parser.parse_args()

    reports = [_load_report(path) for path in args.reports]
    result = evaluate_stability(
        reports,
        min_runs=max(3, int(args.min_runs)),
        max_case_p95_ms=max(1, int(args.max_case_p95_ms)),
        min_source_set_exact_rate=min(1.0, max(0.0, float(args.min_source_set_exact_rate))),
        max_provider_requests_first=(
            max(0, int(args.max_provider_requests_first))
            if args.max_provider_requests_first is not None
            else None
        ),
        max_provider_requests_replay=(
            max(0, int(args.max_provider_requests_replay))
            if args.max_provider_requests_replay is not None
            else None
        ),
    )
    result["report_files"] = [str(path) for path in args.reports]
    result["report_sha256"] = [_sha256(path) for path in args.reports]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
