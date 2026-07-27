#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests


CROSSREF = "https://api.crossref.org/works"
USER_AGENT = "AGI-Saber-Agent-Eval/1.0 (paper-selection-suite; mailto:research@example.com)"
QUERIES = {
    "non-imaging-optics": (
        "nonimaging optics",
        "compound parabolic concentrator",
        "freeform illumination optical design",
        "solar concentrator ray tracing",
        "optical concentrator acceptance angle",
        "etendue illumination optics",
        "concentrating photovoltaic optics",
    ),
    "ai-agent": (
        "large language model agent",
        "LLM agent tool use planning",
        "multi-agent language model coordination",
        "web agent benchmark",
        "language agent memory",
        "agentic AI evaluation reliability",
        "embodied language model agent",
    ),
}
TYPE_MAP = {
    "journal-article": "journal",
    "proceedings-article": "conference",
    "posted-content": "preprint",
    "book-chapter": "book-chapter",
}


def normalize_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def normalize_doi(value: str) -> str:
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(value or "").strip().casefold()).rstrip("./")


def _first_text(value: Any) -> str:
    if isinstance(value, list):
        return str(value[0] if value else "").strip()
    return str(value or "").strip()


def _published(item: dict[str, Any]) -> str:
    for field in ("published-print", "published-online", "published", "issued", "created"):
        parts = ((item.get(field) or {}).get("date-parts") or [])
        if not parts or not parts[0]:
            continue
        values = list(parts[0]) + [1, 1]
        try:
            return date(int(values[0]), int(values[1]), int(values[2])).isoformat()
        except (TypeError, ValueError):
            continue
    return ""


def _authors(item: dict[str, Any]) -> list[str]:
    values = []
    for author in item.get("author") or []:
        name = " ".join(part for part in (str(author.get("given") or "").strip(), str(author.get("family") or "").strip()) if part)
        if name and name not in values:
            values.append(name)
    return values


def _pdf_url(item: dict[str, Any]) -> str:
    for link in item.get("link") or []:
        url = str(link.get("URL") or "").strip()
        content_type = str(link.get("content-type") or "").casefold()
        if url.startswith("https://") and ("pdf" in content_type or url.casefold().endswith(".pdf")):
            return url
    return ""


def _license(item: dict[str, Any]) -> str:
    for entry in item.get("license") or []:
        url = str(entry.get("URL") or "").strip()
        if url:
            return url
    return ""


def fetch_crossref(session: requests.Session, query: str, rows: int, from_date: str, until_date: str) -> list[dict[str, Any]]:
    params = {
        "query.bibliographic": query,
        "filter": f"from-pub-date:{from_date},until-pub-date:{until_date}",
        "rows": str(rows),
        "select": "DOI,title,author,published-print,published-online,published,issued,created,container-title,type,URL,is-referenced-by-count,abstract,license,link",
        "sort": "relevance",
        "order": "desc",
    }
    response = None
    for attempt in range(3):
        response = session.get(CROSSREF, params=params, timeout=(8, 40))
        if response.status_code != 429:
            response.raise_for_status()
            payload = response.json()
            return list(((payload.get("message") or {}).get("items") or []))
        if attempt < 2:
            retry_after = min(8.0, max(1.0, float(response.headers.get("Retry-After") or 2 ** attempt)))
            time.sleep(retry_after)
    assert response is not None
    response.raise_for_status()
    return []


def to_candidate(item: dict[str, Any], *, track: str, query: str, index: int, retrieved_at: str) -> dict[str, Any] | None:
    title = _first_text(item.get("title"))
    authors = _authors(item)
    published = _published(item)
    doi = normalize_doi(item.get("DOI") or "")
    if not title or not authors or not published or not doi:
        return None
    landing = str(item.get("URL") or f"https://doi.org/{quote(doi, safe='/()')}").strip()
    if landing.startswith("http://"):
        landing = "https://" + landing.removeprefix("http://")
    if not landing.startswith("https://"):
        landing = f"https://doi.org/{quote(doi, safe='/()')}"
    pdf = _pdf_url(item)
    license_url = _license(item)
    metadata_url = f"https://api.crossref.org/works/{quote(doi, safe='')}"
    raw_type = str(item.get("type") or "unknown")
    publication_type = TYPE_MAP.get(raw_type, "other" if raw_type != "unknown" else "unknown")
    venue = _first_text(item.get("container-title"))
    provider_id = f"crossref:{doi}"
    return {
        "paper_id": f"paper-s3-{track}-{index:03d}",
        "track": track,
        "title": title,
        "authors": authors,
        "published": published,
        "venue": venue,
        "publication_type": publication_type,
        "identifiers": {"doi": doi, "arxiv_id": "", "provider_id": provider_id},
        "urls": {"landing": landing, "pdf": pdf},
        "abstract": re.sub(r"<[^>]+>", " ", str(item.get("abstract") or "")).strip(),
        "discovery": {
            "provider": "Crossref",
            "query": query,
            "retrieved_at": retrieved_at,
            "citation_count": max(0, int(item.get("is-referenced-by-count") or 0)),
            "is_open_access": "yes" if pdf else "unknown",
            "license": license_url,
        },
        "evidence": {
            "metadata_urls": [metadata_url, landing] if landing != metadata_url else [metadata_url],
            "retraction_checked": False,
            "peer_review_checked": False,
            "oa_checked": False,
        },
        "gold": {
            "label": "pending",
            "topic_relevance": "pending",
            "selection_role": "pending",
            "exclusion_reasons": [],
            "note": "",
        },
        "split": "candidate",
        "review_status": "proposed",
        "provenance": {
            "generator": "build_paper_selection_candidates.py",
            "model": "none",
            "batch": "s3-paper-selection-a-20260723",
            "generated_at": retrieved_at,
        },
    }


def build_track(session: requests.Session, track: str, quota: int, rows_per_query: int, from_date: str, until_date: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    retrieved_at = datetime.now(timezone.utc).isoformat()
    buckets: list[tuple[str, list[dict[str, Any]]]] = []
    failures: list[dict[str, str]] = []
    for query in QUERIES[track]:
        try:
            buckets.append((query, fetch_crossref(session, query, rows_per_query, from_date, until_date)))
        except (requests.RequestException, ValueError) as exc:
            failures.append({"track": track, "query": query, "error": str(exc)})
        time.sleep(0.15)
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    # Round-robin keeps all approved queries represented while preserving the
    # provider relevance order within each query.
    max_bucket = max((len(items) for _, items in buckets), default=0)
    for offset in range(max_bucket):
        for query, items in buckets:
            if offset >= len(items):
                continue
            item = items[offset]
            doi = normalize_doi(item.get("DOI") or "")
            title_key = normalize_title(_first_text(item.get("title")))
            key = f"doi:{doi}" if doi else f"title:{title_key}"
            if not title_key or key in seen:
                continue
            candidate = to_candidate(item, track=track, query=query, index=len(selected) + 1, retrieved_at=retrieved_at)
            if candidate is None:
                continue
            seen.add(key)
            selected.append(candidate)
            if len(selected) == quota:
                return selected, failures
    if len(selected) != quota:
        raise RuntimeError(f"{track}: expected {quota} candidates, got {len(selected)}; failures={failures}")
    return selected, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a metadata-only S3 Paper Selection candidate pool.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--per-track", type=int, default=100)
    parser.add_argument("--rows-per-query", type=int, default=80)
    parser.add_argument("--from-date", default="2018-01-01")
    parser.add_argument("--until-date", default=date.today().isoformat())
    args = parser.parse_args()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for track in QUERIES:
        selected, track_failures = build_track(
            session, track, max(1, args.per_track), max(20, args.rows_per_query), args.from_date, args.until_date
        )
        rows.extend(selected)
        failures.extend(track_failures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "status": "ok",
        "candidate_count": len(rows),
        "track_counts": dict(sorted(Counter(row["track"] for row in rows).items())),
        "provider_counts": dict(sorted(Counter(row["discovery"]["provider"] for row in rows).items())),
        "query_counts": dict(sorted(Counter(row["discovery"]["query"] for row in rows).items())),
        "publication_type_counts": dict(sorted(Counter(row["publication_type"] for row in rows).items())),
        "pdf_url_present_count": sum(bool(row["urls"]["pdf"]) for row in rows),
        "failures": failures,
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "product_ranker_used": False,
        "pdfs_downloaded": 0,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
