#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "apps" / "python-agent"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(APP_ROOT / ".env", override=False)
    load_dotenv(REPO_ROOT / ".env", override=False)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_search_output(payload: str, preferred_domains: list[str]) -> list[dict[str, Any]]:
    pattern = re.compile(
        r"(?ms)^\s*(\d+)\.\s+([^\n]+)\n(https?://[^\s]+)(?:\n(.*?))?(?=\n\s*\d+\.\s+|\Z)"
    )
    preferred = {domain.lower().removeprefix("www.") for domain in preferred_domains}
    rows = []
    seen_urls = set()
    for match in pattern.finditer(str(payload or "")):
        rank = int(match.group(1))
        title = match.group(2).strip()
        url = match.group(3).strip().rstrip(".,)")
        snippet = re.sub(r"\s+", " ", str(match.group(4) or "")).strip()
        if url in seen_urls:
            continue
        seen_urls.add(url)
        domain = (urlparse(url).hostname or "").lower().removeprefix("www.")
        content = f"{title}\n{url}\n{snippet}"
        rows.append({
            "rank": rank,
            "title": title,
            "url": url,
            "domain": domain,
            "snippet": snippet,
            "content_sha256": _sha256_text(content),
            "preferred_domain_match": domain in preferred or any(domain.endswith(f".{item}") for item in preferred),
            "evidence_label": "unreviewed",
        })
    return rows


def should_skip(atomic: dict[str, Any]) -> bool:
    policy = atomic["evidence_policy"]
    reference = atomic["reference_answer"]
    return atomic["expected_behavior"] == "must_abstain" or (
        reference["mode"] == "exact" and int(policy["min_sources"]) == 0
    )


def build_search_query(atomic: dict[str, Any]) -> str:
    question = re.sub(r"\s+", " ", str(atomic.get("question") or "")).strip()
    subject = re.sub(r"\s+", " ", str(atomic.get("subject") or "")).strip()
    compact = question.casefold().replace(" ", "")
    subject_compact = subject.casefold().replace(" ", "")
    reference_markers = ("该", "这两篇", "这篇", "对应", "它", "其", "上述")
    if subject and (any(marker in compact for marker in reference_markers) or subject_compact not in compact):
        return f"{subject} {question}"[:320]
    return question[:320]


def capture_atomic(case_id: str, atomic: dict[str, Any], search_fn, captured_at: str) -> dict[str, Any]:
    query = atomic["question"]
    search_query = build_search_query(atomic)
    required_min_sources = int(atomic["evidence_policy"]["min_sources"])
    snapshot = {
        "snapshot_id": f"web-snapshot-{case_id.removeprefix('web-')}-{atomic['id']}",
        "case_id": case_id,
        "atomic_id": atomic["id"],
        "query": query,
        "query_sha256": _sha256_text(query),
        "search_query": search_query,
        "search_query_sha256": _sha256_text(search_query),
        "captured_at": captured_at,
        "capture_status": "skipped_policy",
        "expected_behavior": atomic["expected_behavior"],
        "backend": "none",
        "request_count": 0,
        "duration_ms": 0,
        "sources": [],
        "required_min_sources": required_min_sources,
        "preferred_source_count": 0,
        "policy_precheck": "skipped",
        "error": "",
        "review_status": "proposed",
    }
    if should_skip(atomic):
        return snapshot

    started = time.monotonic()
    result = search_fn({"query": search_query, "max_results": "4", "allow_advanced": "true"})
    snapshot["duration_ms"] = int((time.monotonic() - started) * 1000)
    snapshot["backend"] = "tavily"
    snapshot["request_count"] = max(1, int(getattr(search_fn, "last_provider_request_count", 1) or 1))
    if not result.success:
        snapshot["capture_status"] = "error"
        snapshot["policy_precheck"] = "fail"
        snapshot["error"] = str(result.error.message if result.error else "search failed")[:500]
        return snapshot
    sources = parse_search_output(result.payload, atomic["evidence_policy"]["preferred_domains"])
    snapshot["sources"] = sources
    snapshot["preferred_source_count"] = sum(bool(source["preferred_domain_match"]) for source in sources)
    snapshot["capture_status"] = "success" if sources else "insufficient"
    snapshot["policy_precheck"] = (
        "pass" if snapshot["preferred_source_count"] >= required_min_sources else "fail"
    )
    if not sources:
        snapshot["error"] = "search returned no inspectable source"
    return snapshot


class CountedTavilySearch:
    def __init__(self, tools_module):
        self.tools_module = tools_module
        self.last_provider_request_count = 0

    def __call__(self, args: dict[str, str]):
        original = self.tools_module._call_tavily
        self.last_provider_request_count = 0

        def counted(*call_args, **call_kwargs):
            self.last_provider_request_count += 1
            return original(*call_args, **call_kwargs)

        self.tools_module._call_tavily = counted
        try:
            return self.tools_module.search_web_tool(args)
        finally:
            self.tools_module._call_tavily = original


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture auditable Web Evidence snapshots without invoking the answer model.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case-limit", type=int)
    parser.add_argument("--case-id", action="append", default=[])
    args = parser.parse_args()
    _load_env()
    from internal.tools import tools as web_tools
    search_web = CountedTavilySearch(web_tools)

    rows = _load_jsonl(args.dataset)
    if args.case_id:
        selected = set(args.case_id)
        rows = [row for row in rows if row["case_id"] in selected]
    if args.case_limit is not None:
        rows = rows[:max(0, args.case_limit)]
    captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    snapshots = []
    for row in rows:
        for atomic in row["atomic_questions"]:
            snapshots.append(capture_atomic(row["case_id"], atomic, search_web, captured_at))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for snapshot in snapshots:
            handle.write(json.dumps(snapshot, ensure_ascii=False, sort_keys=True) + "\n")
    counts: dict[str, int] = {}
    for snapshot in snapshots:
        status = snapshot["capture_status"]
        counts[status] = counts.get(status, 0) + 1
    request_count = sum(int(snapshot["request_count"]) for snapshot in snapshots)
    duration_ms = sum(int(snapshot["duration_ms"]) for snapshot in snapshots)
    output_sha256 = hashlib.sha256(args.output.read_bytes()).hexdigest()
    manifest = {
        "status": "pilot" if args.case_limit or args.case_id else "full_capture_unreviewed",
        "dataset": str(args.dataset),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "output": str(args.output),
        "output_sha256": output_sha256,
        "captured_at": captured_at,
        "case_count": len(rows),
        "snapshot_count": len(snapshots),
        "source_count": sum(len(snapshot["sources"]) for snapshot in snapshots),
        "request_count": request_count,
        "duration_ms": duration_ms,
        "capture_status_counts": dict(sorted(counts.items())),
        "search_cost_per_request": float(os.environ.get("AGI_SEARCH_COST_PER_REQUEST", "0") or 0),
        "estimated_search_cost": round(request_count * float(os.environ.get("AGI_SEARCH_COST_PER_REQUEST", "0") or 0), 8),
        "contains_secret": False,
        "evidence_reviewed": False,
        "validation_or_final_created": False,
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not counts.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
