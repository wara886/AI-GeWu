from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "eval_web_source_stability.py"
SPEC = importlib.util.spec_from_file_location("eval_web_source_stability", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _metric(total=1, passed=1):
    return {"total": total, "passed": passed, "rate": passed / total if total else None}


def _report(
    *,
    url="https://docs.example.test/a",
    cache_hits=1,
    config_hash="config-a",
    p95=100,
    provider_requests=None,
):
    return {
        "status": "ok",
        "split": "tune",
        "dataset_sha256": "dataset-a",
        "evaluator_sha256": "evaluator-a",
        "source_cache_enabled": True,
        "source_acquisition_config_sha256": config_hash,
        "final_split_executed": False,
        "metrics": {name: _metric() for name in MODULE.STRICT_METRICS},
        "runtime": {
            "case_duration_ms_p95": p95,
            "provider_request_count": (
                int(provider_requests) if provider_requests is not None else (0 if cache_hits else 1)
            ),
            "source_acquisition_counts": {
                "cache_snapshot": cache_hits,
                "live_snapshot": 0 if cache_hits else 1,
            },
            "failure_reasons": {},
        },
        "cases": [{
            "case_id": "case-1",
            "atomic_results": [{
                "atomic_id": "q1",
                "source_urls": [url],
            }],
        }],
    }


def test_three_identical_runs_pass_with_cache_replay():
    first = _report(cache_hits=0)
    second = _report(cache_hits=1)
    third = _report(cache_hits=1)

    result = MODULE.evaluate_stability([first, second, third])

    assert result["status"] == "pass"
    assert result["source_stability"]["exact_rate"] == 1.0
    assert result["blockers"] == []


def test_source_drift_fails_even_when_all_quality_metrics_pass():
    reports = [
        _report(cache_hits=0),
        _report(cache_hits=1, url="https://docs.example.test/b"),
        _report(cache_hits=1),
    ]

    result = MODULE.evaluate_stability(reports)

    assert result["status"] == "fail"
    assert result["source_stability"]["drift"]
    assert any("source_set_exact_rate" in blocker for blocker in result["blockers"])


def test_configuration_mismatch_and_missing_replay_fail():
    reports = [
        _report(cache_hits=0),
        _report(cache_hits=0, config_hash="config-b"),
        _report(cache_hits=1),
    ]

    result = MODULE.evaluate_stability(reports)

    assert result["status"] == "fail"
    assert "source_acquisition_config_mismatch" in result["blockers"]
    assert any("cache_replay_missing" in blocker for blocker in result["blockers"])


def test_metric_latency_and_sealed_final_regressions_fail_closed():
    reports = [_report(cache_hits=0), _report(cache_hits=1), _report(cache_hits=1, p95=4_001)]
    reports[1]["metrics"]["generic_authority_coverage"] = _metric(total=2, passed=1)
    reports[2]["split"] = "final"
    reports[2]["final_split_executed"] = True

    result = MODULE.evaluate_stability(reports)

    assert result["status"] == "fail"
    assert "sealed_final_report_is_forbidden" in result["blockers"]
    assert any("metric_regression:generic_authority_coverage" in blocker for blocker in result["blockers"])
    assert any("case_p95_exceeded" in blocker for blocker in result["blockers"])


def test_provider_request_budgets_are_enforced_per_run_role():
    reports = [
        _report(cache_hits=0, provider_requests=5),
        _report(cache_hits=1, provider_requests=2),
        _report(cache_hits=1, provider_requests=0),
    ]

    result = MODULE.evaluate_stability(
        reports,
        max_provider_requests_first=4,
        max_provider_requests_replay=1,
    )

    assert result["status"] == "fail"
    assert result["gates"]["max_provider_requests_first"] == 4
    assert result["gates"]["max_provider_requests_replay"] == 1
    assert any("run_1:provider_request_budget_exceeded:5>4" == item for item in result["blockers"])
    assert any("run_2:provider_request_budget_exceeded:2>1" == item for item in result["blockers"])
