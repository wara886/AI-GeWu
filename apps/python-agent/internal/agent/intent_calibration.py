from __future__ import annotations

import math
import re
from typing import Any, Iterable, Mapping, Sequence


ROUTING_SCOPES = frozenset({"capability", "bypass", "oos"})
CALIBRATION_STATES = frozenset({"uncalibrated", "calibrated"})

_BYPASS_UTTERANCES = frozenset({
    "hi",
    "hello",
    "ok",
    "okay",
    "thanks",
    "thankyou",
    "你好",
    "您好",
    "嗨",
    "嗯",
    "嗯嗯",
    "哦",
    "好的",
    "好",
    "可以",
    "收到",
    "知道了",
    "明白了",
    "谢谢",
    "谢谢你",
    "辛苦了",
    "再见",
})


def infer_routing_scope(
    query: str,
    candidates: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Classify routing scope conservatively without authorizing execution."""

    text = str(query or "").strip()
    compact = _compact(text)
    if not compact or _is_obvious_noise(compact):
        return _scope_result("oos", "empty_or_noise", candidates)
    if compact in _BYPASS_UTTERANCES:
        return _scope_result("bypass", "social_or_acknowledgement", candidates)
    return _scope_result("capability", "routable_request", candidates)


def brier_score(probabilities: Sequence[float], labels: Sequence[int | bool]) -> float:
    scores, binary_labels = _validated_pairs(probabilities, labels)
    return sum((score - label) ** 2 for score, label in zip(scores, binary_labels)) / len(scores)


def expected_calibration_error(
    probabilities: Sequence[float],
    labels: Sequence[int | bool],
    *,
    bins: int = 10,
) -> float:
    scores, binary_labels = _validated_pairs(probabilities, labels)
    bin_count = max(1, int(bins))
    total = len(scores)
    error = 0.0
    for index in range(bin_count):
        lower = index / bin_count
        upper = (index + 1) / bin_count
        members = [
            (score, label)
            for score, label in zip(scores, binary_labels)
            if lower <= score < upper or (index == bin_count - 1 and score == 1.0)
        ]
        if not members:
            continue
        mean_score = sum(item[0] for item in members) / len(members)
        accuracy = sum(item[1] for item in members) / len(members)
        error += len(members) / total * abs(mean_score - accuracy)
    return error


def roc_auc(probabilities: Sequence[float], labels: Sequence[int | bool]) -> float:
    scores, binary_labels = _validated_pairs(probabilities, labels)
    positives = sum(binary_labels)
    negatives = len(binary_labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("roc_auc requires both positive and negative labels")

    ordered = sorted(zip(scores, binary_labels), key=lambda item: item[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2
        positive_rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def temperature_scale(probability: float, temperature: float) -> float:
    score = _probability(probability)
    value = float(temperature)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("temperature must be a positive finite number")
    clipped = min(max(score, 1e-12), 1 - 1e-12)
    logit = math.log(clipped / (1 - clipped)) / value
    return _sigmoid(logit)


def platt_scale(score: float, *, slope: float, intercept: float) -> float:
    values = (float(score), float(slope), float(intercept))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Platt scaling inputs must be finite")
    return _sigmoid(values[1] * values[0] + values[2])


def calibration_report(
    probabilities: Sequence[float],
    labels: Sequence[int | bool],
    *,
    bins: int = 10,
) -> dict[str, Any]:
    scores, binary_labels = _validated_pairs(probabilities, labels)
    return {
        "schema_version": "intent-calibration-report-v1",
        "sample_count": len(scores),
        "positive_count": sum(binary_labels),
        "brier_score": round(brier_score(scores, binary_labels), 6),
        "expected_calibration_error": round(
            expected_calibration_error(scores, binary_labels, bins=bins),
            6,
        ),
        "roc_auc": round(roc_auc(scores, binary_labels), 6),
    }


def _scope_result(
    scope: str,
    reason: str,
    candidates: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    safe_candidates = [item for item in candidates if isinstance(item, Mapping)]
    request_kinds = sorted({
        str(kind)
        for item in safe_candidates
        for kind in item.get("request_kinds") or []
        if str(kind)
    })
    domains = sorted({
        str(item.get("domain") or "")
        for item in safe_candidates
        if str(item.get("domain") or "")
    })
    return {
        "routing_scope": scope,
        "routing_scope_reason": reason,
        "request_kind_candidates": request_kinds,
        "candidate_domains": domains,
        "calibration_status": "uncalibrated",
        "production_threshold_eligible": False,
    }


def _validated_pairs(
    probabilities: Sequence[float],
    labels: Sequence[int | bool],
) -> tuple[list[float], list[int]]:
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("probabilities and labels must have the same non-zero length")
    scores = [_probability(value) for value in probabilities]
    binary_labels: list[int] = []
    for label in labels:
        if label not in (0, 1, False, True):
            raise ValueError("labels must be binary")
        binary_labels.append(int(label))
    return scores, binary_labels


def _probability(value: float) -> float:
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("probabilities must be finite values in [0, 1]")
    return score


def _compact(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", value.lower())


def _is_obvious_noise(compact: str) -> bool:
    return len(compact) >= 4 and len(set(compact)) == 1


def _sigmoid(value: float) -> float:
    if value >= 0:
        factor = math.exp(-value)
        return 1 / (1 + factor)
    factor = math.exp(value)
    return factor / (1 + factor)


__all__ = [
    "CALIBRATION_STATES",
    "ROUTING_SCOPES",
    "brier_score",
    "calibration_report",
    "expected_calibration_error",
    "infer_routing_scope",
    "platt_scale",
    "roc_auc",
    "temperature_scale",
]
