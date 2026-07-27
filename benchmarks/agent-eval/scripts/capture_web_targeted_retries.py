#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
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
    from dotenv import load_dotenv
    load_dotenv(APP_ROOT / ".env", override=False)
    load_dotenv(REPO_ROOT / ".env", override=False)


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _source(item: dict[str, Any], rank: int, preferred: set[str], sanitize) -> dict[str, Any] | None:
    url = str(item.get("url") or "").strip()
    title = str(item.get("title") or url).strip()
    if not url.startswith(("http://", "https://")) or not title:
        return None
    domain = (urlparse(url).hostname or "").lower().removeprefix("www.")
    snippet = sanitize(item.get("content") or "")
    content = f"{title}\n{url}\n{snippet}"
    return {
        "rank": rank,
        "title": title,
        "url": url,
        "domain": domain,
        "snippet": snippet,
        "content_sha256": _sha_text(content),
        "preferred_domain_match": domain in preferred or any(domain.endswith(f".{item}") for item in preferred),
        "evidence_label": "unreviewed",
    }


def capture_plan(
    base: dict[str, Any],
    plan: dict[str, Any],
    call_tavily,
    filter_results,
    sanitize,
    captured_at: str,
) -> tuple[dict[str, Any], int]:
    started = time.monotonic()
    raw_results: list[dict[str, Any]] = []
    http_attempts = 0
    errors = []
    for query in plan["queries"]:
        try:
            payload = {
                "query": query,
                "search_depth": plan["search_depth"],
                "include_answer": False,
                "max_results": plan["max_results_per_query"],
                "include_domains": plan["include_domains"],
            }
            if plan["search_depth"] == "advanced":
                payload["chunks_per_source"] = 3
            response, attempts = call_tavily(payload)
            http_attempts += attempts
            raw_results.extend(filter_results(
                response.get("results") or [],
                limit=plan["max_results_per_query"],
                query=query,
            ))
        except Exception as exc:
            attempts = int(getattr(exc, "http_attempts", 1) or 1)
            http_attempts += attempts
            errors.append(str(exc)[:300])
    preferred = {domain.lower().removeprefix("www.") for domain in plan["include_domains"]}
    sources = []
    seen_urls = set()
    for item in raw_results:
        source = _source(item, len(sources) + 1, preferred, sanitize)
        if source and source["url"] not in seen_urls:
            seen_urls.add(source["url"])
            sources.append(source)
        if len(sources) >= 8:
            break
    status = "success" if sources else ("error" if errors else "insufficient")
    combined_query = " || ".join(plan["queries"])
    required = int(base["required_min_sources"])
    preferred_count = sum(bool(source["preferred_domain_match"]) for source in sources)
    snapshot = {
        "snapshot_id": base["snapshot_id"],
        "case_id": base["case_id"],
        "atomic_id": base["atomic_id"],
        "query": base["query"],
        "query_sha256": base["query_sha256"],
        "search_query": combined_query,
        "search_query_sha256": _sha_text(combined_query),
        "captured_at": captured_at,
        "capture_status": status,
        "expected_behavior": base["expected_behavior"],
        "backend": "tavily",
        "request_count": min(12, max(1, http_attempts)),
        "duration_ms": int((time.monotonic() - started) * 1000),
        "sources": sources,
        "required_min_sources": required,
        "preferred_source_count": preferred_count,
        "policy_precheck": "pass" if preferred_count >= required else "fail",
        "error": "; ".join(errors)[:500] if not sources else "",
        "review_status": "proposed",
    }
    return snapshot, http_attempts


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture reviewer-directed Web Evidence retries.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshot-id", action="append", default=[])
    parser.add_argument("--exclude-snapshot-id", action="append", default=[])
    args = parser.parse_args()
    _load_env()
    from internal.tools import tools as web_tools

    baseline = {row["snapshot_id"]: row for row in _load(args.baseline)}
    plans = _load(args.plan)
    if args.snapshot_id:
        selected = set(args.snapshot_id)
        plans = [plan for plan in plans if plan["snapshot_id"] in selected]
    if args.exclude_snapshot_id:
        excluded = set(args.exclude_snapshot_id)
        plans = [plan for plan in plans if plan["snapshot_id"] not in excluded]
    api_key, api_url = web_tools._resolve_tavily_config()
    if not api_key:
        raise SystemExit("Tavily API key is not configured")

    def call_tavily(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        attempts = 0
        original_post = web_tools.requests.post

        def counted_post(*call_args, **call_kwargs):
            nonlocal attempts
            attempts += 1
            return original_post(*call_args, **call_kwargs)

        web_tools.requests.post = counted_post
        try:
            return web_tools._call_tavily(api_url, api_key, payload), attempts
        except Exception as exc:
            setattr(exc, "http_attempts", attempts)
            raise
        finally:
            web_tools.requests.post = original_post

    captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    snapshots = []
    total_http_attempts = 0
    for plan in plans:
        snapshot, attempts = capture_plan(
            baseline[plan["snapshot_id"]], plan, call_tavily,
            web_tools._filter_web_results, web_tools._sanitize_web_snippet, captured_at,
        )
        snapshots.append(snapshot)
        total_http_attempts += attempts
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for snapshot in snapshots:
            handle.write(json.dumps(snapshot, ensure_ascii=False, sort_keys=True) + "\n")
    status_counts: dict[str, int] = {}
    for snapshot in snapshots:
        status_counts[snapshot["capture_status"]] = status_counts.get(snapshot["capture_status"], 0) + 1
    manifest = {
        "status": "semantic_targeted_retry_unreviewed",
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "retry_snapshot_count": len(snapshots),
        "source_count": sum(len(snapshot["sources"]) for snapshot in snapshots),
        "http_attempt_count": total_http_attempts,
        "capture_status_counts": dict(sorted(status_counts.items())),
        "evidence_reviewed": False,
        "validation_or_final_created": False,
        "monetary_cost_status": "unknown_search_price_not_configured",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
