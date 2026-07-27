#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


SHA_RE = re.compile(r"^[a-f0-9]{64}$")
SNAPSHOT_ID_RE = re.compile(r"^web-snapshot-[a-z0-9-]+$")
REQUIRED_FIELDS = {
    "snapshot_id", "case_id", "atomic_id", "query", "query_sha256", "search_query",
    "search_query_sha256", "captured_at",
    "capture_status", "expected_behavior", "backend", "request_count", "duration_ms",
    "sources", "required_min_sources", "preferred_source_count", "policy_precheck",
    "error", "review_status",
}
REQUIRED_SOURCE_FIELDS = {
    "rank", "title", "url", "domain", "snippet", "content_sha256",
    "preferred_domain_match", "evidence_label",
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


def validate_snapshot(row: dict[str, Any]) -> list[str]:
    errors = []
    if set(row) != REQUIRED_FIELDS:
        errors.append("snapshot has an invalid field set")
    if not isinstance(row.get("snapshot_id"), str) or not SNAPSHOT_ID_RE.fullmatch(row["snapshot_id"]):
        errors.append("invalid snapshot_id")
    if not isinstance(row.get("query"), str) or not row["query"].strip():
        errors.append("query must be non-empty")
    if not isinstance(row.get("query_sha256"), str) or row["query_sha256"] != hashlib.sha256(str(row.get("query") or "").encode()).hexdigest():
        errors.append("query_sha256 mismatch")
    if not isinstance(row.get("search_query"), str) or not row["search_query"].strip():
        errors.append("search_query must be non-empty")
    if not isinstance(row.get("search_query_sha256"), str) or row["search_query_sha256"] != hashlib.sha256(str(row.get("search_query") or "").encode()).hexdigest():
        errors.append("search_query_sha256 mismatch")
    try:
        datetime.fromisoformat(str(row.get("captured_at")).replace("Z", "+00:00"))
    except ValueError:
        errors.append("captured_at must be ISO date-time")
    status = row.get("capture_status")
    if status not in {"success", "insufficient", "skipped_policy", "pending_dependency", "error"}:
        errors.append("invalid capture_status")
    if row.get("expected_behavior") not in {"answer", "partial_or_abstain", "must_abstain"}:
        errors.append("invalid expected_behavior")
    if row.get("backend") not in {"tavily", "none"}:
        errors.append("invalid backend")
    request_count = row.get("request_count")
    if not isinstance(request_count, int) or isinstance(request_count, bool) or not 0 <= request_count <= 12:
        errors.append("invalid request_count")
    if not isinstance(row.get("duration_ms"), int) or isinstance(row.get("duration_ms"), bool) or row["duration_ms"] < 0:
        errors.append("invalid duration_ms")
    sources = row.get("sources")
    if not isinstance(sources, list):
        errors.append("sources must be a list")
        sources = []
    seen_urls = set()
    for source in sources:
        if not isinstance(source, dict) or set(source) != REQUIRED_SOURCE_FIELDS:
            errors.append("source has an invalid field set")
            continue
        url = str(source.get("url") or "")
        domain = (urlparse(url).hostname or "").lower().removeprefix("www.")
        if not domain or source.get("domain") != domain:
            errors.append("source domain does not match URL")
        if url in seen_urls:
            errors.append("duplicate source URL")
        seen_urls.add(url)
        if not isinstance(source.get("content_sha256"), str) or not SHA_RE.fullmatch(source["content_sha256"]):
            errors.append("invalid source content_sha256")
        if source.get("evidence_label") not in {"unreviewed", "supports", "refutes", "context_only", "irrelevant"}:
            errors.append("invalid evidence_label")
    required_min_sources = row.get("required_min_sources")
    preferred_source_count = row.get("preferred_source_count")
    if not isinstance(required_min_sources, int) or isinstance(required_min_sources, bool) or not 0 <= required_min_sources <= 4:
        errors.append("invalid required_min_sources")
    if not isinstance(preferred_source_count, int) or isinstance(preferred_source_count, bool) or preferred_source_count < 0:
        errors.append("invalid preferred_source_count")
    elif preferred_source_count != sum(bool(source.get("preferred_domain_match")) for source in sources):
        errors.append("preferred_source_count mismatch")
    if row.get("policy_precheck") not in {"pass", "fail", "skipped", "pending_review"}:
        errors.append("invalid policy_precheck")
    if status == "success" and not sources:
        errors.append("success snapshot requires sources")
    if status in {"insufficient", "skipped_policy", "pending_dependency", "error"} and sources:
        errors.append(f"{status} snapshot must not contain sources")
    if status == "skipped_policy" and (request_count != 0 or row.get("backend") != "none"):
        errors.append("skipped_policy must perform zero requests with backend=none")
    if status == "skipped_policy" and row.get("policy_precheck") != "skipped":
        errors.append("skipped_policy requires policy_precheck=skipped")
    if status == "pending_dependency" and (request_count != 0 or row.get("backend") != "none"):
        errors.append("pending_dependency must perform zero requests with backend=none")
    if status == "pending_dependency" and row.get("policy_precheck") != "pending_review":
        errors.append("pending_dependency requires policy_precheck=pending_review")
    if status in {"success", "insufficient", "error"} and (request_count < 1 or row.get("backend") != "tavily"):
        errors.append("search captures require at least one provider request with backend=tavily")
    if status == "success" and row.get("policy_precheck") == "pass" and preferred_source_count < required_min_sources:
        errors.append("policy_precheck pass does not meet preferred source minimum")
    if row.get("review_status") not in {"proposed", "reviewed", "frozen"}:
        errors.append("invalid review_status")
    if not isinstance(row.get("error"), str):
        errors.append("error must be a string")
    return errors


def validate_file(path: Path) -> dict[str, Any]:
    rows, errors = _load(path)
    ids = []
    statuses: Counter[str] = Counter()
    for row in rows:
        line_number = row.pop("__line__")
        errors.extend(f"{path}:{line_number}: {message}" for message in validate_snapshot(row))
        ids.append(row.get("snapshot_id"))
        statuses.update([str(row.get("capture_status") or "")])
    if len(ids) != len(set(ids)):
        errors.append("duplicate snapshot_id")
    return {
        "status": "ok" if not errors else "error",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "snapshot_count": len(rows),
        "capture_status_counts": dict(sorted(statuses.items())),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Web Evidence Snapshot JSONL.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate_file(args.snapshot)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
