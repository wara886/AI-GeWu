#!/usr/bin/env python3
"""Export owner-scoped Hybrid Shadow disagreements for local human review."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = ROOT / "apps" / "python-agent"
PRIVATE_ROOT = ROOT / "benchmarks" / "agent-eval" / "private"
DEFAULT_OUTPUT = PRIVATE_ROOT / f"client_route_disagreements_{date.today().isoformat()}.jsonl"
ALLOWED_COMPARISONS = frozenset({"partial", "mismatch"})

_EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")
_IDENTITY = re.compile(r"(?<!\d)\d{17}[0-9Xx](?!\d)")
_URL = re.compile(r"(?i)https?://[^\s<>'\"]+")
_MAC_PATH = re.compile(r"(?<!\w)/(?:Users|home)/[^\s,;]+")
_WINDOWS_PATH = re.compile(r"(?i)\b[A-Z]:\\[^\s,;]+")
_UUID = re.compile(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def redact_private_query(value: str) -> str:
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))
    from internal.security import redact_sensitive_text

    text = redact_sensitive_text(str(value or ""))
    for pattern, replacement in (
        (_EMAIL, "<email>"),
        (_PHONE, "<phone>"),
        (_IDENTITY, "<id>"),
        (_MAC_PATH, "<path>"),
        (_WINDOWS_PATH, "<path>"),
        (_URL, "<url>"),
        (_UUID, "<uuid>"),
    ):
        text = pattern.sub(replacement, text)
    return text


def _safe_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item or "").strip()]


def _safe_intents(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        {
            "id": str(item.get("id") or ""),
            "route": str(item.get("route") or ""),
            "dependencies": _safe_list(item.get("dependencies")),
            "constraints": _safe_list(item.get("constraints")),
            "requires_confirmation": bool(item.get("requires_confirmation", False)),
        }
        for item in value
        if isinstance(item, Mapping)
    ]


def _safe_request_context(value: Any) -> dict[str, Any]:
    context = value if isinstance(value, Mapping) else {}
    return {
        "use_rag": bool(context.get("use_rag", False)),
        "use_web": bool(context.get("use_web", False)),
        "rag_loaded": bool(context.get("rag_loaded", True)),
        "explicit": bool(context.get("explicit", False)),
        "selected_tool_count": max(0, int(context.get("selected_tool_count") or 0)),
        "intent_override": str(context.get("intent_override") or ""),
        "multimodal_context_count": max(0, int(context.get("multimodal_context_count") or 0)),
        "route_lock": str(context.get("route_lock") or ""),
    }


def _observed_date(value: Any) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    text = str(value or "")
    return text[:10] if len(text) >= 10 else ""


def build_candidate(
    state: Mapping[str, Any],
    *,
    created_at: Any = None,
    include_redacted_query: bool = False,
) -> dict[str, Any] | None:
    shadow = state.get("intent_shadow") if isinstance(state.get("intent_shadow"), Mapping) else {}
    hybrid = shadow.get("hybrid_shadow") if isinstance(shadow.get("hybrid_shadow"), Mapping) else {}
    comparison = str(hybrid.get("route_comparison") or "")
    if str(hybrid.get("status") or "") != "completed" or comparison not in ALLOWED_COMPARISONS:
        return None

    query_sha256 = str(shadow.get("query_sha256") or hybrid.get("query_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", query_sha256):
        return None
    candidate = {
        "schema_version": "client-route-private-candidate-v1",
        "candidate_id": f"crp-{query_sha256[:16]}",
        "query_sha256": query_sha256,
        "query_chars": int(shadow.get("query_chars") or hybrid.get("query_chars") or 0),
        "observed_date": _observed_date(created_at),
        "request_context": _safe_request_context(shadow.get("request_context")),
        "legacy_execution": {
            "actual_mode": str(shadow.get("actual_mode") or ""),
            "actual_routes": _safe_list(shadow.get("actual_routes")),
            "deterministic_effective_routes": _safe_list(shadow.get("effective_planned_routes")),
            "route_comparison": str(shadow.get("route_comparison") or ""),
            "context_conflicts": _safe_list(shadow.get("context_conflicts")),
        },
        "hybrid_observation": {
            "effective_planned_routes": _safe_list(hybrid.get("effective_planned_routes")),
            "actual_routes": _safe_list(hybrid.get("actual_routes")),
            "route_comparison": comparison,
            "planned_route_coverage": float(hybrid.get("planned_route_coverage") or 0.0),
            "needs_clarification": bool(hybrid.get("needs_clarification", False)),
            "global_constraints": _safe_list(hybrid.get("global_constraints")),
            "context_conflicts": _safe_list(hybrid.get("context_conflicts")),
            "intents": _safe_intents(hybrid.get("intents")),
            "plan_sha256": str(hybrid.get("plan_sha256") or ""),
            "prompt_sha256": str(hybrid.get("prompt_sha256") or ""),
        },
        "review": {
            "status": "needs_human_review",
            "expected_routes": [],
            "expected_intents": [],
            "notes": "",
        },
        "final_split_executed": False,
    }

    if include_redacted_query:
        response = state.get("response") if isinstance(state.get("response"), Mapping) else {}
        query = str(response.get("query") or "")
        if query and _sha256_text(query) == query_sha256:
            candidate["query_redacted"] = redact_private_query(query)
            candidate["query_export_status"] = "redacted"
        else:
            candidate["query_export_status"] = "omitted_hash_mismatch"
    else:
        candidate["query_export_status"] = "hash_only"
    return candidate


def build_candidates(
    rows: Iterable[tuple[Mapping[str, Any], Any]],
    *,
    include_redacted_query: bool = False,
    excluded_query_hashes: Iterable[str] = (),
    excluded_task_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    candidates = []
    seen = set()
    excluded = set(excluded_query_hashes)
    controlled = set(excluded_task_ids)
    for state, created_at in rows:
        if str(state.get("task_id") or "") in controlled:
            continue
        candidate = build_candidate(
            state,
            created_at=created_at,
            include_redacted_query=include_redacted_query,
        )
        if not candidate or candidate["query_sha256"] in excluded:
            continue
        key = (candidate["query_sha256"], candidate["hybrid_observation"]["plan_sha256"])
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)
    return candidates


def build_inventory(
    rows: Iterable[tuple[Mapping[str, Any], Any]],
    *,
    excluded_query_hashes: Iterable[str] = (),
    excluded_task_ids: Iterable[str] = (),
) -> dict[str, Any]:
    status_counts: Counter[str] = Counter()
    natural_status_counts: Counter[str] = Counter()
    comparison_counts: Counter[str] = Counter()
    all_comparison_counts: Counter[str] = Counter()
    trace_count = 0
    natural_trace_count = 0
    controlled_trace_count = 0
    raw_disagreements = 0
    excluded_disagreements = 0
    controlled_disagreements = 0
    excluded = set(excluded_query_hashes)
    controlled = set(excluded_task_ids)
    for state, _created_at in rows:
        shadow = state.get("intent_shadow") if isinstance(state.get("intent_shadow"), Mapping) else {}
        hybrid = shadow.get("hybrid_shadow") if isinstance(shadow.get("hybrid_shadow"), Mapping) else {}
        if not hybrid:
            continue
        trace_count += 1
        status = str(hybrid.get("status") or "unknown")
        status_counts[status] += 1
        is_controlled = str(state.get("task_id") or "") in controlled
        if is_controlled:
            controlled_trace_count += 1
        else:
            natural_trace_count += 1
            natural_status_counts[status] += 1
        if status == "completed":
            comparison = str(hybrid.get("route_comparison") or "unknown")
            all_comparison_counts[comparison] += 1
            if is_controlled:
                if comparison in ALLOWED_COMPARISONS:
                    controlled_disagreements += 1
                continue
            comparison_counts[comparison] += 1
            if comparison in ALLOWED_COMPARISONS:
                raw_disagreements += 1
                query_sha256 = str(shadow.get("query_sha256") or hybrid.get("query_sha256") or "")
                if query_sha256 in excluded:
                    excluded_disagreements += 1
    natural_completed = natural_status_counts["completed"]
    disagreements = raw_disagreements - excluded_disagreements
    return {
        "shadow_trace_count": trace_count,
        "natural_shadow_trace_count": natural_trace_count,
        "controlled_trace_count": controlled_trace_count,
        "status_counts": dict(sorted(status_counts.items())),
        "natural_status_counts": dict(sorted(natural_status_counts.items())),
        "completed_comparison_counts": dict(sorted(comparison_counts.items())),
        "all_completed_comparison_counts": dict(sorted(all_comparison_counts.items())),
        "raw_collectable_disagreement_count": raw_disagreements,
        "excluded_known_regression_trace_count": excluded_disagreements,
        "controlled_collectable_disagreement_count": controlled_disagreements,
        "collectable_disagreement_count": disagreements,
        "disagreement_rate": round(disagreements / natural_completed, 6) if natural_completed else None,
        "raw_disagreement_rate": round(raw_disagreements / natural_completed, 6) if natural_completed else None,
    }


def _resolved_private_query_hashes(private_root: Path = PRIVATE_ROOT) -> set[str]:
    """Load only adjudicated hashes from explicitly frozen private manifests."""
    hashes: set[str] = set()
    for path in sorted(private_root.glob("*manifest*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping) or payload.get("status") != "frozen_private_regression":
            continue
        for case in payload.get("cases") or []:
            if not isinstance(case, Mapping):
                continue
            adjudication = case.get("adjudication") if isinstance(case.get("adjudication"), Mapping) else {}
            query_sha256 = str(case.get("query_sha256") or "")
            if (
                adjudication.get("status") == "resolved"
                and re.fullmatch(r"[0-9a-f]{64}", query_sha256)
            ):
                hashes.add(query_sha256)
    return hashes


def _iter_task_ids(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        task_id = str(value.get("task_id") or "")
        if task_id:
            yield task_id
        for nested in value.values():
            yield from _iter_task_ids(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _iter_task_ids(nested)


def _controlled_private_task_ids(private_root: Path = PRIVATE_ROOT) -> set[str]:
    """Load task IDs explicitly marked as regression/replay rather than natural traffic."""
    task_ids: set[str] = set()
    for path in sorted(private_root.glob("*manifest*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping) or payload.get("status") != "frozen_private_regression":
            continue
        policy = payload.get("policy") if isinstance(payload.get("policy"), Mapping) else {}
        if payload.get("natural_user_feedback") is not False and policy.get("eligible_as_natural_trace") is not False:
            continue
        task_ids.update(_iter_task_ids(payload.get("cases") or []))
    return task_ids


def _private_output(path: Path) -> Path:
    output = path.expanduser().resolve()
    private_root = PRIVATE_ROOT.resolve()
    if output != private_root and private_root not in output.parents:
        raise ValueError(f"private routing exports must stay under {private_root}")
    return output


def _fetch_rows(username: str, limit: int) -> list[tuple[dict[str, Any], Any]]:
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))
    import main
    import psycopg2

    cfg = main.default_config()
    connection = psycopg2.connect(
        host=cfg.pg_host,
        port=cfg.pg_port,
        user=cfg.pg_user,
        password=cfg.pg_password,
        dbname=cfg.pg_database,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT id::text FROM users WHERE username = %s", (username,))
            user = cursor.fetchone()
            if not user:
                raise ValueError("requested owner does not exist")
            cursor.execute(
                """SELECT state, created_at
                   FROM task_snapshots
                   WHERE state->>'user_id' = %s
                     AND state->'intent_shadow'->'hybrid_shadow' IS NOT NULL
                   ORDER BY created_at ASC
                   LIMIT %s""",
                (user[0], max(1, min(int(limit or 200), 2000))),
            )
            return [(dict(state or {}), created_at) for state, created_at in cursor.fetchall()]
    finally:
        connection.close()


def _export_status(inventory: Mapping[str, Any], candidates: list[dict[str, Any]]) -> str:
    if int(inventory.get("natural_shadow_trace_count") or 0) == 0:
        return "awaiting_real_traces"
    if candidates:
        return "ready_for_review"
    if int(inventory.get("excluded_known_regression_trace_count") or 0) > 0:
        return "no_new_disagreements_observed"
    if int((inventory.get("status_counts") or {}).get("scheduled") or 0) > 0:
        return "collecting"
    return "no_disagreements_observed"


def _write_export(
    output: Path,
    candidates: list[dict[str, Any]],
    inventory: Mapping[str, Any],
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in candidates)
    output.write_text(payload, encoding="utf-8")
    report_path = output.with_name(output.stem + "_report.json")
    comparisons = Counter(item["hybrid_observation"]["route_comparison"] for item in candidates)
    report = {
        "schema_version": "client-route-private-export-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": _export_status(inventory, candidates),
        **dict(inventory),
        "candidate_count": len(candidates),
        "comparison_counts": dict(sorted(comparisons.items())),
        "redacted_query_count": sum("query_redacted" in item for item in candidates),
        "dataset_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "output_is_git_ignored": True,
        "requires_human_adjudication": True,
        "final_split_executed": False,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", default="war")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--include-redacted-query",
        action="store_true",
        help="Include locally redacted query text after verifying its SHA-256 fingerprint.",
    )
    args = parser.parse_args()
    output = _private_output(args.output)
    rows = _fetch_rows(str(args.username or "war"), args.limit)
    resolved_hashes = _resolved_private_query_hashes()
    controlled_task_ids = _controlled_private_task_ids()
    inventory = build_inventory(
        rows,
        excluded_query_hashes=resolved_hashes,
        excluded_task_ids=controlled_task_ids,
    )
    inventory["resolved_private_query_hash_count"] = len(resolved_hashes)
    inventory["controlled_private_task_id_count"] = len(controlled_task_ids)
    candidates = build_candidates(
        rows,
        include_redacted_query=bool(args.include_redacted_query),
        excluded_query_hashes=resolved_hashes,
        excluded_task_ids=controlled_task_ids,
    )
    status = _export_status(inventory, candidates)
    report_path = _write_export(output, candidates, inventory)
    print(json.dumps({
        "status": status,
        **inventory,
        "candidate_count": len(candidates),
        "output": str(output),
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
