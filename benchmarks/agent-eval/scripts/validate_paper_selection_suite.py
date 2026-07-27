#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any


PAPER_ID_RE = re.compile(r"^paper-s3-[a-z0-9-]+$")
TRACKS = {"non-imaging-optics", "ai-agent"}
PUBLICATION_TYPES = {"journal", "conference", "preprint", "book-chapter", "other", "unknown"}
PROVIDERS = {"arXiv", "Crossref", "OpenAlex", "Semantic Scholar"}
LABELS = {"pending", "eligible", "ineligible", "insufficient_evidence"}
RELEVANCE = {"pending", "high", "medium", "low", "out_of_scope", "insufficient_evidence"}
ROLES = {"pending", "frontier", "formal", "both", "neither", "insufficient_evidence"}
EXCLUSIONS = {
    "off_topic", "incidental_keyword", "medical_imaging_only", "not_agent_research",
    "retracted", "duplicate", "no_lawful_pdf", "unverified_peer_review",
    "stale_without_formal_value", "insufficient_metadata", "other",
}
CASE_FIELDS = {
    "paper_id", "track", "title", "authors", "published", "venue", "publication_type",
    "identifiers", "urls", "abstract", "discovery", "evidence", "gold", "split",
    "review_status", "provenance",
}


def normalize_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iso_datetime(value: Any) -> bool:
    try:
        datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_case(row: dict[str, Any], mode: str) -> list[str]:
    errors: list[str] = []
    if set(row) != CASE_FIELDS:
        missing = sorted(CASE_FIELDS - set(row))
        extra = sorted(set(row) - CASE_FIELDS)
        if missing:
            errors.append(f"missing fields: {', '.join(missing)}")
        if extra:
            errors.append(f"unexpected fields: {', '.join(extra)}")
    if not isinstance(row.get("paper_id"), str) or not PAPER_ID_RE.fullmatch(row["paper_id"]):
        errors.append("invalid paper_id")
    if row.get("track") not in TRACKS:
        errors.append("invalid track")
    if not isinstance(row.get("title"), str) or not row["title"].strip():
        errors.append("title must be non-empty")
    authors = row.get("authors")
    if not isinstance(authors, list) or not authors or any(not isinstance(x, str) or not x.strip() for x in authors):
        errors.append("authors must contain non-empty strings")
    try:
        date.fromisoformat(str(row.get("published")))
    except ValueError:
        errors.append("published must be an ISO date")
    if row.get("publication_type") not in PUBLICATION_TYPES:
        errors.append("invalid publication_type")

    identifiers = row.get("identifiers")
    if not isinstance(identifiers, dict) or set(identifiers) != {"doi", "arxiv_id", "provider_id"}:
        errors.append("identifiers must contain exactly doi/arxiv_id/provider_id")
    elif not isinstance(identifiers.get("provider_id"), str) or not identifiers["provider_id"].strip():
        errors.append("provider_id must be non-empty")
    urls = row.get("urls")
    if not isinstance(urls, dict) or set(urls) != {"landing", "pdf"}:
        errors.append("urls must contain exactly landing/pdf")
    else:
        if not str(urls.get("landing") or "").startswith("https://"):
            errors.append("landing URL must use HTTPS")
        if urls.get("pdf") and not str(urls["pdf"]).startswith("https://"):
            errors.append("PDF URL must use HTTPS")

    discovery = row.get("discovery")
    if not isinstance(discovery, dict) or set(discovery) != {"provider", "query", "retrieved_at", "citation_count", "is_open_access", "license"}:
        errors.append("invalid discovery field set")
    else:
        if discovery.get("provider") not in PROVIDERS:
            errors.append("invalid discovery provider")
        if not isinstance(discovery.get("query"), str) or not discovery["query"].strip():
            errors.append("discovery query must be non-empty")
        if not _iso_datetime(discovery.get("retrieved_at")):
            errors.append("retrieved_at must be ISO date-time")
        count = discovery.get("citation_count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            errors.append("citation_count must be a non-negative integer")
        if discovery.get("is_open_access") not in {"yes", "no", "unknown"}:
            errors.append("invalid is_open_access")

    evidence = row.get("evidence")
    if not isinstance(evidence, dict) or set(evidence) != {"metadata_urls", "retraction_checked", "peer_review_checked", "oa_checked"}:
        errors.append("invalid evidence field set")
    else:
        metadata_urls = evidence.get("metadata_urls")
        if not isinstance(metadata_urls, list) or not metadata_urls or any(not str(x).startswith("https://") for x in metadata_urls):
            errors.append("metadata_urls must contain HTTPS URLs")
        elif len(metadata_urls) != len(set(metadata_urls)):
            errors.append("metadata_urls contains duplicates")
        for field in ("retraction_checked", "peer_review_checked", "oa_checked"):
            if not isinstance(evidence.get(field), bool):
                errors.append(f"{field} must be boolean")

    gold = row.get("gold")
    if not isinstance(gold, dict) or set(gold) != {"label", "topic_relevance", "selection_role", "exclusion_reasons", "note"}:
        errors.append("invalid gold field set")
        gold = {}
    if gold.get("label") not in LABELS:
        errors.append("invalid gold label")
    if gold.get("topic_relevance") not in RELEVANCE:
        errors.append("invalid topic_relevance")
    if gold.get("selection_role") not in ROLES:
        errors.append("invalid selection_role")
    exclusions = gold.get("exclusion_reasons")
    if not isinstance(exclusions, list) or any(value not in EXCLUSIONS for value in exclusions):
        errors.append("invalid exclusion_reasons")
    elif len(exclusions) != len(set(exclusions)):
        errors.append("duplicate exclusion_reasons")
    if mode == "candidate":
        if row.get("split") != "candidate" or row.get("review_status") != "proposed":
            errors.append("candidate rows require candidate/proposed")
        if gold.get("label") != "pending" or gold.get("topic_relevance") != "pending" or gold.get("selection_role") != "pending" or exclusions:
            errors.append("candidate gold must remain pending and empty")
    elif mode == "adjudicated":
        if row.get("split") != "candidate" or row.get("review_status") != "adjudicated":
            errors.append("adjudicated rows require candidate/adjudicated")
        if gold.get("label") == "pending" or gold.get("topic_relevance") == "pending" or gold.get("selection_role") == "pending":
            errors.append("adjudicated gold cannot be pending")
    elif mode == "frozen":
        if row.get("split") not in {"tune", "validation", "final"} or row.get("review_status") != "frozen":
            errors.append("frozen rows require a frozen split/status")
        if gold.get("label") == "pending" or gold.get("topic_relevance") == "pending" or gold.get("selection_role") == "pending":
            errors.append("frozen gold cannot be pending")
    else:
        errors.append("unsupported mode")

    provenance = row.get("provenance")
    if not isinstance(provenance, dict) or set(provenance) != {"generator", "model", "batch", "generated_at"}:
        errors.append("invalid provenance field set")
    elif not _iso_datetime(provenance.get("generated_at")):
        errors.append("provenance.generated_at must be ISO date-time")
    return errors


def validate_dataset(path: Path, mode: str, expected_count: int | None = None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            if not isinstance(row, dict):
                errors.append(f"{path}:{line_number}: row must be an object")
                continue
            rows.append(row)
            errors.extend(f"{path}:{line_number}: {message}" for message in validate_case(row, mode))
    ids = [str(row.get("paper_id") or "") for row in rows]
    for value, count in Counter(ids).items():
        if value and count > 1:
            errors.append(f"duplicate paper_id: {value}")
    identity_keys: list[str] = []
    for row in rows:
        identifiers = row.get("identifiers") or {}
        key = str(identifiers.get("doi") or identifiers.get("arxiv_id") or normalize_title(row.get("title") or "")).casefold()
        identity_keys.append(key)
    for value, count in Counter(identity_keys).items():
        if value and count > 1:
            errors.append(f"duplicate paper identity: {value}")
    if expected_count is not None and len(rows) != expected_count:
        errors.append(f"expected {expected_count} cases, got {len(rows)}")
    tracks = Counter(str(row.get("track") or "") for row in rows)
    if expected_count == 200 and tracks != Counter({"non-imaging-optics": 100, "ai-agent": 100}):
        errors.append(f"candidate track quota mismatch: {dict(tracks)}")
    labels = Counter(str((row.get("gold") or {}).get("label") or "") for row in rows)
    return {
        "status": "ok" if not errors else "error",
        "path": str(path),
        "sha256": _sha256(path),
        "paper_count": len(rows),
        "track_counts": dict(sorted(tracks.items())),
        "label_counts": dict(sorted(labels.items())),
        "provider_counts": dict(sorted(Counter(str((row.get("discovery") or {}).get("provider") or "") for row in rows).items())),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Paper Selection Suite data without running product ranking.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mode", choices=("candidate", "adjudicated", "frozen"), default="candidate")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate_dataset(args.dataset, args.mode, args.expected_count)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
