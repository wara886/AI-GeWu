#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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


def capture_extract_plan(
    base: dict[str, Any],
    plan: dict[str, Any],
    call_extract,
    sanitize,
    captured_at: str,
) -> tuple[dict[str, Any], int]:
    started = time.monotonic()
    error = ""
    try:
        response, http_attempts = call_extract({
            "urls": plan["urls"],
            "query": plan["query"],
            "chunks_per_source": plan["max_chunks_per_source"],
            "extract_depth": plan["extract_depth"],
            "format": "markdown",
            "include_images": False,
        })
    except Exception as exc:
        response = {"results": []}
        http_attempts = max(1, int(getattr(exc, "http_attempts", 1) or 1))
        error = str(exc)[:500]
    base_sources = {source["url"]: source for source in base["sources"]}
    sources = []
    for item in response.get("results") or []:
        url = str(item.get("url") or "").strip()
        original = base_sources.get(url)
        raw_content = sanitize(item.get("raw_content") or item.get("content") or "")
        if not original or not raw_content:
            continue
        content = f"{original['title']}\n{url}\n{raw_content}"
        sources.append({
            "rank": len(sources) + 1,
            "title": original["title"],
            "url": url,
            "domain": original["domain"],
            "snippet": raw_content,
            "content_sha256": _sha_text(content),
            "preferred_domain_match": bool(original["preferred_domain_match"]),
            "evidence_label": "unreviewed",
        })
    status = "success" if sources else ("error" if error else "insufficient")
    required = int(base["required_min_sources"])
    preferred_count = sum(bool(source["preferred_domain_match"]) for source in sources)
    combined_query = f"extract: {plan['query']}"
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
        "request_count": max(1, int(http_attempts)),
        "duration_ms": int((time.monotonic() - started) * 1000),
        "sources": sources,
        "required_min_sources": required,
        "preferred_source_count": preferred_count,
        "policy_precheck": "pass" if preferred_count >= required else "fail",
        "error": "" if sources else (error or "Tavily Extract returned no inspectable content for the selected URLs."),
        "review_status": "proposed",
    }
    return snapshot, int(http_attempts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Tavily Extract evidence for unresolved Web snapshots.")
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
    api_key, search_url = web_tools._resolve_tavily_config()
    if not api_key:
        raise SystemExit("Tavily API key is not configured")
    extract_url = f"{search_url.rsplit('/', 1)[0]}/extract"

    def call_extract(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        attempts = 0
        original_post = web_tools.requests.post

        def counted_post(*call_args, **call_kwargs):
            nonlocal attempts
            attempts += 1
            call_kwargs["timeout"] = max(45.0, float(call_kwargs.get("timeout") or 0))
            return original_post(*call_args, **call_kwargs)

        web_tools.requests.post = counted_post
        try:
            response = web_tools._call_tavily(extract_url, api_key, payload)
            return response, attempts
        except Exception as exc:
            setattr(exc, "http_attempts", attempts)
            raise
        finally:
            web_tools.requests.post = original_post

    captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    snapshots = []
    total_attempts = 0
    for plan in plans:
        snapshot, attempts = capture_extract_plan(
            baseline[plan["snapshot_id"]], plan, call_extract,
            web_tools._sanitize_web_snippet, captured_at,
        )
        snapshots.append(snapshot)
        total_attempts += attempts
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for snapshot in snapshots:
            handle.write(json.dumps(snapshot, ensure_ascii=False, sort_keys=True) + "\n")
    status_counts = Counter(snapshot["capture_status"] for snapshot in snapshots)
    manifest = {
        "status": "extract_retry_unreviewed",
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "snapshot_count": len(snapshots),
        "source_count": sum(len(snapshot["sources"]) for snapshot in snapshots),
        "http_attempt_count": total_attempts,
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
