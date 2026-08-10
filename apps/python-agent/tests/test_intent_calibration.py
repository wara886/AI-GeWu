from __future__ import annotations

import pytest

from internal.agent.intent_calibration import (
    brier_score,
    calibration_report,
    expected_calibration_error,
    infer_routing_scope,
    platt_scale,
    roc_auc,
    temperature_scale,
)


def test_scope_distinguishes_capability_bypass_and_conservative_oos():
    candidate = [{
        "route": "web",
        "domain": "knowledge",
        "request_kinds": ["retrieval"],
    }]

    capability = infer_routing_scope("请联网查询最新标准", candidate)
    bypass = infer_routing_scope("好的", [])
    empty = infer_routing_scope("  ... ", [])
    noise = infer_routing_scope("啊啊啊啊", [])
    code_or_hash = infer_routing_scope("a84f0d77c301", [])

    assert capability == {
        "routing_scope": "capability",
        "routing_scope_reason": "routable_request",
        "request_kind_candidates": ["retrieval"],
        "candidate_domains": ["knowledge"],
        "calibration_status": "uncalibrated",
        "production_threshold_eligible": False,
    }
    assert bypass["routing_scope"] == "bypass"
    assert empty["routing_scope"] == "oos"
    assert noise["routing_scope"] == "oos"
    assert code_or_hash["routing_scope"] == "capability"


def test_calibration_metrics_are_deterministic_and_tie_aware():
    scores = [0.1, 0.4, 0.35, 0.8]
    labels = [0, 0, 1, 1]

    assert brier_score(scores, labels) == pytest.approx(0.158125)
    assert expected_calibration_error(scores, labels, bins=2) == pytest.approx(0.0875)
    assert roc_auc(scores, labels) == pytest.approx(0.75)
    assert roc_auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)
    assert calibration_report(scores, labels, bins=2) == {
        "schema_version": "intent-calibration-report-v1",
        "sample_count": 4,
        "positive_count": 2,
        "brier_score": 0.158125,
        "expected_calibration_error": 0.0875,
        "roc_auc": 0.75,
    }


def test_temperature_and_platt_scaling_are_bounded_and_monotonic():
    assert temperature_scale(0.8, 2.0) < 0.8
    assert temperature_scale(0.8, 0.5) > 0.8
    assert platt_scale(0.2, slope=3.0, intercept=-1.0) < platt_scale(
        0.8,
        slope=3.0,
        intercept=-1.0,
    )
    with pytest.raises(ValueError):
        temperature_scale(0.5, 0)


def test_metrics_reject_invalid_or_single_class_inputs():
    with pytest.raises(ValueError):
        brier_score([], [])
    with pytest.raises(ValueError):
        expected_calibration_error([1.2], [1])
    with pytest.raises(ValueError):
        roc_auc([0.1, 0.2], [0, 0])
