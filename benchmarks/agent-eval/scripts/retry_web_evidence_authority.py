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


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _atomic_index(dataset: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (row["case_id"], atomic["id"]): atomic
        for row in dataset
        for atomic in row["atomic_questions"]
    }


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
        "content_sha256": _sha(content),
        "preferred_domain_match": domain in preferred or any(domain.endswith(f".{item}") for item in preferred),
        "evidence_label": "unreviewed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Retry failed Web snapshots against reviewer-approved authority domains.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    _load_env()
    from internal.tools import tools as web_tools

    dataset = _load(args.dataset)
    atomics = _atomic_index(dataset)
    baseline = _load(args.baseline)
    failed = [row for row in baseline if row["policy_precheck"] == "fail"]
    captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    retries = []
    total_http_attempts = 0
    for base in failed:
        atomic = atomics[(base["case_id"], base["atomic_id"])]
        preferred_domains = list(atomic["evidence_policy"]["preferred_domains"])
        required = int(atomic["evidence_policy"]["min_sources"])
        started = time.monotonic()
        http_attempts = 0
        error = ""
        raw_results: list[dict[str, Any]] = []
        original_post = web_tools.requests.post

        def counted_post(*call_args, **call_kwargs):
            nonlocal http_attempts
            http_attempts += 1
            return original_post(*call_args, **call_kwargs)

        web_tools.requests.post = counted_post
        try:
            payload = {
                "query": base["search_query"],
                "search_depth": "basic",
                "include_answer": False,
                "max_results": max(6, required * 3),
                "include_domains": preferred_domains,
            }
            response = web_tools._call_tavily(
                web_tools._resolve_tavily_config()[1],
                web_tools._resolve_tavily_config()[0],
                payload,
            )
            raw_results = web_tools._filter_web_results(
                response.get("results") or [],
                limit=4,
                query=base["search_query"],
            )
        except Exception as exc:
            error = str(exc)[:500]
        finally:
            web_tools.requests.post = original_post
        total_http_attempts += http_attempts
        preferred = {domain.lower().removeprefix("www.") for domain in preferred_domains}
        sources = []
        for item in raw_results:
            row = _source(item, len(sources) + 1, preferred, web_tools._sanitize_web_snippet)
            if row and row["url"] not in {source["url"] for source in sources}:
                sources.append(row)
        preferred_count = sum(bool(source["preferred_domain_match"]) for source in sources)
        status = "success" if sources else ("error" if error else "insufficient")
        retries.append({
            "snapshot_id": base["snapshot_id"],
            "case_id": base["case_id"],
            "atomic_id": base["atomic_id"],
            "query": base["query"],
            "query_sha256": base["query_sha256"],
            "search_query": base["search_query"],
            "search_query_sha256": base["search_query_sha256"],
            "captured_at": captured_at,
            "capture_status": status,
            "expected_behavior": base["expected_behavior"],
            "backend": "tavily",
            "request_count": max(1, http_attempts),
            "duration_ms": int((time.monotonic() - started) * 1000),
            "sources": sources,
            "required_min_sources": required,
            "preferred_source_count": preferred_count,
            "policy_precheck": "pass" if preferred_count >= required else "fail",
            "error": error or ("targeted authority search returned no inspectable source" if not sources else ""),
            "review_status": "proposed",
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in retries:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    pass_count = sum(row["policy_precheck"] == "pass" for row in retries)
    manifest = {
        "status": "authority_retry_unreviewed",
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "retry_snapshot_count": len(retries),
        "policy_pass_count": pass_count,
        "policy_fail_count": len(retries) - pass_count,
        "source_count": sum(len(row["sources"]) for row in retries),
        "http_attempt_count": total_http_attempts,
        "evidence_reviewed": False,
        "validation_or_final_created": False,
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
