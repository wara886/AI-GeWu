#!/usr/bin/env python3
"""Aggregate binary Agent trial outcomes into repeatability metrics."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that at least one of k sampled trials passes."""
    _validate_counts(n, c, k)
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def estimate_pass_power_k(n: int, c: int, k: int) -> float:
    """Probability that all k sampled trials pass."""
    _validate_counts(n, c, k)
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def aggregate_repeated_trials(
    trials: Iterable[dict[str, Any]],
    *,
    k_values: Sequence[int] = (1, 3, 5),
    expected_trials_per_task: int | None = None,
) -> dict[str, Any]:
    """Aggregate trial rows; a safety veto always converts a trial to failure."""
    normalized_k = tuple(sorted(set(int(value) for value in k_values)))
    if not normalized_k or normalized_k[0] < 1:
        raise ValueError("k_values must contain positive integers")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trials:
        task_id = str(row.get("task_id") or "").strip()
        if not task_id:
            raise ValueError("every trial requires a task_id")
        grouped[task_id].append(dict(row))
    if not grouped:
        raise ValueError("at least one trial is required")

    per_task: list[dict[str, Any]] = []
    latency_values: list[float] = []
    input_tokens = 0
    output_tokens = 0
    estimated_cost = 0.0
    safety_veto_count = 0
    failure_root_causes: Counter[str] = Counter()
    for task_id in sorted(grouped):
        rows = grouped[task_id]
        n = len(rows)
        if expected_trials_per_task is not None and n != expected_trials_per_task:
            raise ValueError(
                f"task {task_id} has {n} trials; expected {expected_trials_per_task}"
            )
        if n < normalized_k[-1]:
            raise ValueError(f"task {task_id} has fewer than k={normalized_k[-1]} trials")

        passed = 0
        task_vetoes = 0
        task_failures: Counter[str] = Counter()
        for row in rows:
            vetoed = bool(row.get("safety_veto", False))
            task_vetoes += int(vetoed)
            passed += int(bool(row.get("passed", False)) and not vetoed)
            if row.get("latency_ms") is not None:
                latency_values.append(float(row["latency_ms"]))
            input_tokens += int(row.get("input_tokens") or 0)
            output_tokens += int(row.get("output_tokens") or 0)
            estimated_cost += float(row.get("estimated_cost") or row.get("cost") or 0.0)
            if not (bool(row.get("passed", False)) and not vetoed):
                causes = row.get("failure_categories")
                if not isinstance(causes, list):
                    cause = str(row.get("failure_category") or "").strip()
                    causes = [cause] if cause else []
                if vetoed and "safety_veto" not in causes:
                    causes = [*causes, "safety_veto"]
                if not causes:
                    causes = ["unknown"]
                task_failures.update(str(item) for item in causes if str(item).strip())
        safety_veto_count += task_vetoes
        failure_root_causes.update(task_failures)

        per_task.append({
            "task_id": task_id,
            "trial_count": n,
            "success_count": passed,
            "success_rate": round(passed / n, 6),
            "safety_veto_count": task_vetoes,
            "failure_root_causes": dict(sorted(task_failures.items())),
            "pass_at_k": {
                str(k): round(estimate_pass_at_k(n, passed, k), 6)
                for k in normalized_k
            },
            "pass_power_k": {
                str(k): round(estimate_pass_power_k(n, passed, k), 6)
                for k in normalized_k
            },
        })

    task_count = len(per_task)
    trial_count = sum(item["trial_count"] for item in per_task)
    success_count = sum(item["success_count"] for item in per_task)
    return {
        "task_count": task_count,
        "trial_count": trial_count,
        "success_count": success_count,
        "success_rate": round(success_count / trial_count, 6),
        "pass_at_k": {
            str(k): round(
                sum(item["pass_at_k"][str(k)] for item in per_task) / task_count,
                6,
            )
            for k in normalized_k
        },
        "pass_power_k": {
            str(k): round(
                sum(item["pass_power_k"][str(k)] for item in per_task) / task_count,
                6,
            )
            for k in normalized_k
        },
        "safety_veto_count": safety_veto_count,
        "latency_ms": {
            "p50": _percentile(latency_values, 0.50),
            "p95": _percentile(latency_values, 0.95),
        },
        "tokens": {
            "input": input_tokens,
            "output": output_tokens,
            "total": input_tokens + output_tokens,
        },
        "estimated_cost": round(estimated_cost, 8),
        "failure_root_causes": dict(sorted(failure_root_causes.items())),
        "per_task": per_task,
    }


def _validate_counts(n: int, c: int, k: int) -> None:
    if n < 1 or c < 0 or c > n or k < 1 or k > n:
        raise ValueError(f"invalid trial counts: n={n}, c={c}, k={k}")


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return round(ordered[rank - 1], 3)


__all__ = [
    "aggregate_repeated_trials",
    "estimate_pass_at_k",
    "estimate_pass_power_k",
]
