#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


SNAPSHOT_ID_RE = re.compile(r"^web-snapshot-[a-z0-9-]+$")
DOMAIN_RE = re.compile(r"^[A-Za-z0-9.-]+$")
REQUIRED_FIELDS = {
    "snapshot_id", "gap_reason", "queries", "include_domains",
    "max_results_per_query", "search_depth", "uses_reference_answer",
}


def _load(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows = []
    errors = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            row["__line__"] = line_number
            rows.append(row)
    return rows, errors


def validate_plan(row: dict[str, Any]) -> list[str]:
    errors = []
    if set(row) != REQUIRED_FIELDS:
        errors.append("plan has an invalid field set")
    snapshot_id = row.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not SNAPSHOT_ID_RE.fullmatch(snapshot_id):
        errors.append("invalid snapshot_id")
    if not isinstance(row.get("gap_reason"), str) or not row["gap_reason"].strip():
        errors.append("gap_reason must be non-empty")
    queries = row.get("queries")
    if not isinstance(queries, list) or not 1 <= len(queries) <= 3:
        errors.append("queries must contain one to three entries")
        queries = []
    elif len(queries) != len(set(queries)):
        errors.append("queries must be unique")
    for query in queries:
        if not isinstance(query, str) or not 3 <= len(query.strip()) <= 320:
            errors.append("invalid query")
    domains = row.get("include_domains")
    if not isinstance(domains, list) or not 1 <= len(domains) <= 6:
        errors.append("include_domains must contain one to six entries")
        domains = []
    elif len(domains) != len(set(domains)):
        errors.append("include_domains must be unique")
    for domain in domains:
        if not isinstance(domain, str) or not DOMAIN_RE.fullmatch(domain):
            errors.append("invalid include_domain")
    maximum = row.get("max_results_per_query")
    if not isinstance(maximum, int) or isinstance(maximum, bool) or not 2 <= maximum <= 8:
        errors.append("max_results_per_query must be between 2 and 8")
    if row.get("search_depth") not in {"basic", "advanced"}:
        errors.append("invalid search_depth")
    if row.get("uses_reference_answer") is not False:
        errors.append("uses_reference_answer must be false")
    return errors


def validate_file(plan_path: Path, adjudication_path: Path) -> dict[str, Any]:
    plans, errors = _load(plan_path)
    adjudications, adjudication_errors = _load(adjudication_path)
    errors.extend(adjudication_errors)
    retry_ids = {
        row.get("snapshot_id") for row in adjudications
        if row.get("decision") == "retry_targeted"
    }
    plan_ids = []
    for row in plans:
        line_number = row.pop("__line__")
        errors.extend(f"{plan_path}:{line_number}: {message}" for message in validate_plan(row))
        plan_ids.append(row.get("snapshot_id"))
    if len(plan_ids) != len(set(plan_ids)):
        errors.append("duplicate snapshot_id in retry plan")
    missing = sorted(retry_ids - set(plan_ids))
    unexpected = sorted(set(plan_ids) - retry_ids)
    if missing:
        errors.append(f"retry plan is missing {len(missing)} adjudicated retry ids")
    if unexpected:
        errors.append(f"retry plan contains {len(unexpected)} non-retry ids")
    return {
        "status": "ok" if not errors else "error",
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "adjudication_sha256": hashlib.sha256(adjudication_path.read_bytes()).hexdigest(),
        "plan_count": len(plans),
        "expected_retry_count": len(retry_ids),
        "missing_snapshot_ids": missing,
        "unexpected_snapshot_ids": unexpected,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a Web Evidence targeted-retry plan.")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate_file(args.plan, args.adjudication)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
