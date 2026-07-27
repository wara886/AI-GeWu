from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "analyze_web_snapshot_gaps.py"
SPEC = importlib.util.spec_from_file_location("analyze_web_snapshot_gaps", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def _row(status: str, policy: str, *, duration: int, requests: int, preferred: bool):
    sources = [] if status != "success" else [{"domain": "example.com", "preferred_domain_match": preferred}]
    return {
        "snapshot_id": f"web-snapshot-{status}-{duration}",
        "capture_status": status,
        "policy_precheck": policy,
        "duration_ms": duration,
        "request_count": requests,
        "sources": sources,
        "preferred_source_count": int(preferred),
    }


def test_gap_report_does_not_treat_http_success_as_gold():
    rows = [
        _row("success", "pass", duration=100, requests=1, preferred=True),
        _row("success", "fail", duration=300, requests=2, preferred=False),
        _row("insufficient", "fail", duration=200, requests=1, preferred=False),
        _row("skipped_policy", "skipped", duration=0, requests=0, preferred=False),
    ]
    report = MODULE.analyze(rows)
    assert report["search_success_rate"] == 0.666667
    assert report["policy_precheck_pass_rate"] == 0.333333
    assert report["provider_request_count"] == 4
    assert report["gate"]["can_freeze_validation_or_final"] is False
