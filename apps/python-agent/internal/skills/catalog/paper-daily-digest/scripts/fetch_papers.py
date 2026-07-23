#!/usr/bin/env python3
"""Discover, rank, and download lawful OA papers for both digest tracks."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import hashlib
from io import BytesIO
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests

from pypdf import PdfReader


OPENALEX = "https://api.openalex.org/works"
SEMANTIC_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/search"
ARXIV = "https://export.arxiv.org/api/query"
UNPAYWALL = "https://api.unpaywall.org/v2"
USER_AGENT = "AGI-Saber-Paper-Digest/1.2 (lawful open-access research workflow)"
TRACKS = {
    "non-imaging-optics": {
        "queries": (
            "nonimaging optics",
            "compound parabolic concentrator",
            "freeform illumination optics",
            "solar concentrator ray tracing",
            "nonimaging optical concentrator acceptance angle",
            "concentrating photovoltaic optical design",
            "freeform optical design illumination",
        ),
        "semantic_query": "nonimaging optics compound parabolic concentrator freeform illumination",
        "arxiv": 'all:"nonimaging optics" OR all:"compound parabolic concentrator" OR all:"solar concentrator" OR all:etendue',
        "must": (
            "nonimaging", "non-imaging", "nonimaging optical", "compound parabolic", "cpc",
            "etendue", "étendue", "solar concentrator", "solar concentration",
            "optical concentrator", "optical concentration", "concentrating photovoltaic",
            "freeform illumination", "freeform optical",
        ),
        "support": ("optics", "concentrator", "illumination", "ray tracing", "collector"),
        "domain_anchors": (
            "optical design", "collection efficiency", "irradiance distribution",
            "acceptance angle", "concentration ratio", "ray tracing", "ray-tracing",
            "refracting surface", "reflector", "radiance conservation", "illumination",
        ),
    },
    "ai-agent": {
        "queries": (
            "LLM agent tool use planning",
            "agentic AI evaluation reliability",
            "multi-agent language model coordination",
        ),
        "semantic_query": "LLM agent tool use planning memory multi-agent evaluation reliability",
        "arxiv": 'all:"LLM agent" OR all:"language model agent" OR all:"agentic AI" OR all:"multi-agent"',
        "must": ("llm agent", "language model agent", "agentic", "multi-agent", "multiagent", "ai agent"),
        "support": ("tool use", "planning", "memory", "evaluation", "reliability", "coordination", "web agent", "embodied agent"),
    },
}


def normalize_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def canonical_title(value: str) -> str:
    text = re.sub(r"\b(?:preprint|accepted manuscript|author manuscript|early access|arxiv)\b", " ", str(value or ""), flags=re.I)
    return normalize_title(text)


def normalize_url(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return raw.lower().rstrip("/")
        host = parsed.hostname.lower()
        port = f":{parsed.port}" if parsed.port and not (
            parsed.scheme.lower() == "http" and parsed.port == 80
        ) and not (parsed.scheme.lower() == "https" and parsed.port == 443) else ""
        path = re.sub(r"/{2,}", "/", parsed.path or "/")
        if path != "/":
            path = path.rstrip("/")
        query = urlencode(sorted(
            (key, val) for key, val in parse_qsl(parsed.query, keep_blank_values=True)
            if not key.lower().startswith("utm_") and key.lower() not in {"fbclid", "gclid", "ref", "source"}
        ))
        return urlunparse(("https", host + port, path, "", query, ""))
    except (TypeError, ValueError):
        return raw.lower().rstrip("/")


def invert_abstract(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    pairs = [(int(position), token) for token, positions in index.items() for position in positions]
    return " ".join(token for _, token in sorted(pairs))


def request(session: requests.Session, url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout=(6, 25)) -> requests.Response:
    merged = {"User-Agent": USER_AGENT, **(headers or {})}
    last_error: Exception | None = None
    for attempt in range(2):
        bounded_timeout = timeout
        deadline = getattr(session, "_agi_deadline", None)
        if isinstance(deadline, (int, float)):
            remaining = float(deadline) - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("paper discovery deadline exceeded")
            bounded_timeout = (
                max(0.5, min(float(timeout[0]), remaining)),
                max(0.5, min(float(timeout[1]), remaining)),
            )
        try:
            response = session.get(url, params=params, headers=merged, timeout=bounded_timeout, allow_redirects=True)
            if response.status_code in {429, 500, 502, 503, 504}:
                raise requests.HTTPError(f"HTTP {response.status_code}", response=response)
            response.raise_for_status()
            return response
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(str(last_error or "request failed"))


def _openalex_locations(work: dict[str, Any]) -> list[dict[str, Any]]:
    locations: list[dict[str, Any]] = []
    seen = set()
    for item in [work.get("best_oa_location"), *(work.get("locations") or [])]:
        if not isinstance(item, dict):
            continue
        url = normalize_url(item.get("pdf_url") or "")
        if not url or url in seen:
            continue
        seen.add(url)
        normalized = dict(item)
        normalized["pdf_url"] = url
        locations.append(normalized)
    return locations


def _openalex_location(work: dict[str, Any]) -> dict[str, Any]:
    locations = _openalex_locations(work)
    return locations[0] if locations else {}


def search_openalex(session: requests.Session, queries: list[str] | tuple[str, ...], from_date: date, mailto: str, api_key: str) -> list[dict[str, Any]]:
    candidates = []
    seen = set()
    for query in queries:
        params = {
            "search": query,
            "filter": f"from_publication_date:{from_date.isoformat()},is_oa:true",
            "sort": "publication_date:desc,cited_by_count:desc",
            "per-page": "50",
            "select": "id,ids,doi,title,publication_date,authorships,primary_location,best_oa_location,locations,open_access,cited_by_count,abstract_inverted_index,type,is_retracted",
        }
        if mailto:
            params["mailto"] = mailto
        if api_key:
            params["api_key"] = api_key
        payload = request(session, OPENALEX, params=params).json()
        for work in payload.get("results") or []:
            if work.get("id") in seen:
                continue
            seen.add(work.get("id"))
            locations = _openalex_locations(work)
            location = locations[0] if locations else {}
            primary = work.get("primary_location") or {}
            source = primary.get("source") or {}
            if not location:
                continue
            candidates.append({
                "title": work.get("title") or "",
                "authors": [str((item.get("author") or {}).get("display_name") or "").strip() for item in work.get("authorships") or [] if str((item.get("author") or {}).get("display_name") or "").strip()],
                "published": work.get("publication_date") or "",
                "venue": source.get("display_name") or source.get("host_organization_name") or work.get("type") or "",
                "doi": str(work.get("doi") or "").removeprefix("https://doi.org/"),
                "arxiv_id": str((work.get("ids") or {}).get("arxiv") or "").rsplit("/", 1)[-1],
                "provider_id": work.get("id") or "",
                "provider": "OpenAlex",
                "landing_url": location.get("landing_page_url") or primary.get("landing_page_url") or work.get("id") or "",
                "pdf_url": location.get("pdf_url") or "",
                "pdf_urls": [item.get("pdf_url") for item in locations if item.get("pdf_url")],
                "license": location.get("license") or (work.get("open_access") or {}).get("oa_status") or "",
                "abstract_original": invert_abstract(work.get("abstract_inverted_index")),
                "citation_count": int(work.get("cited_by_count") or 0),
                "publication_type": str(work.get("type") or ""),
                "peer_reviewed": bool(source.get("display_name")) and str(source.get("display_name") or "").lower() != "arxiv",
                "retracted": bool(work.get("is_retracted")),
                "retraction_checked": True,
            })
    return candidates


def search_semantic_scholar(session: requests.Session, query: str, from_date: date, api_key: str) -> list[dict[str, Any]]:
    headers = {"x-api-key": api_key} if api_key else {}
    params = {
        "query": query,
        "limit": "100",
        "fields": "title,authors,venue,publicationDate,year,abstract,citationCount,externalIds,url,isOpenAccess,openAccessPdf,publicationTypes",
        "publicationDateOrYear": f"{from_date.isoformat()}:",
    }
    payload = request(session, SEMANTIC_SCHOLAR, params=params, headers=headers).json()
    candidates = []
    for paper in payload.get("data") or []:
        oa = paper.get("openAccessPdf") or {}
        pdf_url = str(oa.get("url") or "")
        if not paper.get("isOpenAccess") or not pdf_url.startswith("https://"):
            continue
        external = paper.get("externalIds") or {}
        arxiv_id = str(external.get("ArXiv") or "")
        candidates.append({
            "title": paper.get("title") or "",
            "authors": [str(item.get("name") or "").strip() for item in paper.get("authors") or [] if str(item.get("name") or "").strip()],
            "published": paper.get("publicationDate") or (str(paper.get("year")) if paper.get("year") else ""),
            "venue": paper.get("venue") or ((paper.get("publicationTypes") or [""])[0]),
            "doi": str(external.get("DOI") or ""),
            "arxiv_id": arxiv_id,
            "provider_id": paper.get("paperId") or "",
            "provider": "Semantic Scholar",
            "landing_url": paper.get("url") or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else ""),
            "pdf_url": pdf_url,
            "license": oa.get("status") or "openAccessPdf",
            "abstract_original": paper.get("abstract") or "",
            "citation_count": int(paper.get("citationCount") or 0),
            "publication_type": ", ".join(str(value) for value in paper.get("publicationTypes") or []),
            "peer_reviewed": any(str(value).lower() in {"journalarticle", "conference", "review"} for value in paper.get("publicationTypes") or []),
            "retracted": False,
            "retraction_checked": False,
        })
    return candidates


def search_arxiv(session: requests.Session, query: str, from_date: date) -> list[dict[str, Any]]:
    response = request(session, ARXIV, params={
        "search_query": query,
        "start": "0",
        "max_results": "100",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }, timeout=(6, 20))
    root = ET.fromstring(response.content)
    atom = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    candidates = []
    for entry in root.findall("a:entry", atom):
        published = str(entry.findtext("a:published", default="", namespaces=atom))
        try:
            if date.fromisoformat(published[:10]) < from_date:
                continue
        except ValueError:
            pass
        landing = str(entry.findtext("a:id", default="", namespaces=atom))
        arxiv_id = landing.rstrip("/").rsplit("/", 1)[-1].split("v", 1)[0]
        pdf_url = next((str(link.attrib.get("href") or "") for link in entry.findall("a:link", atom) if link.attrib.get("title") == "pdf"), "")
        candidates.append({
            "title": re.sub(r"\s+", " ", entry.findtext("a:title", default="", namespaces=atom)).strip(),
            "authors": [str(node.findtext("a:name", default="", namespaces=atom)).strip() for node in entry.findall("a:author", atom)],
            "published": published[:10],
            "venue": str(entry.findtext("x:journal_ref", default="arXiv", namespaces=atom) or "arXiv"),
            "doi": str(entry.findtext("x:doi", default="", namespaces=atom)),
            "arxiv_id": arxiv_id,
            "provider_id": arxiv_id,
            "provider": "arXiv",
            "landing_url": landing,
            "pdf_url": pdf_url.replace("http://", "https://"),
            "license": "arXiv author-provided",
            "abstract_original": re.sub(r"\s+", " ", entry.findtext("a:summary", default="", namespaces=atom)).strip(),
            "citation_count": 0,
            "publication_type": "preprint",
            "peer_reviewed": False,
            "retracted": False,
            "retraction_checked": False,
        })
    return candidates


def enrich_unpaywall(session: requests.Session, candidate: dict[str, Any], mailto: str) -> dict[str, Any]:
    if not candidate.get("doi") or not mailto:
        return candidate
    try:
        payload = request(session, f"{UNPAYWALL}/{candidate['doi']}", params={"email": mailto}).json()
        locations = [payload.get("best_oa_location"), *(payload.get("oa_locations") or [])]
        urls = [
            normalize_url((location or {}).get("url_for_pdf") or "")
            for location in locations if isinstance(location, dict)
        ]
        urls = list(dict.fromkeys(url for url in urls if url.startswith("https://")))
        location = payload.get("best_oa_location") or {}
        if payload.get("is_oa") and urls:
            existing_urls = [candidate.get("pdf_url"), *(candidate.get("pdf_urls") or [])]
            candidate.update({
                "pdf_url": candidate.get("pdf_url") or urls[0],
                "pdf_urls": list(dict.fromkeys(str(url) for url in [*existing_urls, *urls] if str(url or "").startswith("https://"))),
                "landing_url": location.get("url_for_landing_page") or candidate.get("landing_url") or "",
                "license": location.get("license") or candidate.get("license") or "",
                "provider": f"{candidate.get('provider')} + Unpaywall",
            })
    except Exception:
        pass
    return candidate


def candidate_pdf_urls(candidate: dict[str, Any]) -> list[str]:
    values = [candidate.get("pdf_url"), *(candidate.get("pdf_urls") or [])]
    arxiv_id = str(candidate.get("arxiv_id") or "").strip()
    arxiv_id = re.sub(r"v\d+$", "", arxiv_id).removesuffix(".pdf")
    if arxiv_id:
        values.append(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
    return list(dict.fromkeys(normalize_url(value) for value in values if normalize_url(value).startswith("https://")))


def topical_score(track: str, candidate: dict[str, Any]) -> tuple[float, list[str]]:
    spec = TRACKS[track]
    title = str(candidate.get("title") or "").lower()
    abstract = str(candidate.get("abstract_original") or "").lower()
    corpus = f"{title} {abstract}"
    must_hits = [term for term in spec["must"] if term in corpus]
    support_hits = [term for term in spec["support"] if term in corpus]
    if not must_hits or (track == "ai-agent" and not support_hits):
        return -1000.0, []
    title_hits = [term for term in spec["must"] if term in title]
    if track == "non-imaging-optics":
        domain_hits = [term for term in spec["domain_anchors"] if term in corpus]
        # Reject incidental mentions (for example a quantum-dot paper that only
        # lists luminescent solar concentrators as a possible application).
        if not title_hits and not domain_hits:
            return -1000.0, []
        score = len(must_hits) * 10.0 + len(domain_hits) * 7.0 + len(title_hits) * 14.0
        return min(52.0, score), list(dict.fromkeys(title_hits + must_hits + domain_hits))[:10]
    return min(48.0, len(must_hits) * 12.0 + len(support_hits) * 4.0 + len(title_hits) * 8.0), list(dict.fromkeys(title_hits + must_hits + support_hits))[:10]


def candidate_score(track: str, candidate: dict[str, Any], today: date) -> tuple[float, list[str]]:
    annotate_publication_quality(candidate)
    if bool(candidate.get("retracted")):
        return -1000.0, ["已标记撤稿，排除"]
    topic, hits = topical_score(track, candidate)
    if topic < 0:
        return topic, []
    try:
        published = date.fromisoformat(str(candidate.get("published") or "")[:10])
        age_days = max(0, (today - published).days)
    except ValueError:
        age_days = 3650
    recency = max(0.0, 30.0 - min(age_days, 730) * 30.0 / 730.0)
    citations = min(float(candidate.get("citation_count") or 0), 250.0) / 250.0 * 12.0
    venue_text = str(candidate.get("venue") or "").lower()
    tier_points = {"A*": 12.0, "formal": 8.0, "preprint": 3.0, "unknown": 2.0}
    venue = tier_points.get(str(candidate.get("venue_tier") or "unknown"), 2.0)
    provider = 7.0 if candidate.get("provider") == "OpenAlex" else (6.0 if candidate.get("provider") == "Semantic Scholar" else 4.0)
    return topic + recency + citations + venue + provider, [f"主题命中: {', '.join(hits)}", f"时效分: {recency:.1f}", f"引用分: {citations:.1f}", f"期刊/会议等级: {candidate.get('venue_tier')}", f"同行评审: {'是' if candidate.get('peer_reviewed') else '否/未确认'}", f"来源: {candidate.get('provider')}"]


def annotate_publication_quality(candidate: dict[str, Any]) -> dict[str, Any]:
    venue = str(candidate.get("venue") or "").strip().lower()
    publication_type = str(candidate.get("publication_type") or "").lower()
    top_markers = (
        "nature", "science", "optica", "optics express", "applied optics",
        "solar energy", "energy conversion and management", "acl", "emnlp",
        "neurips", "icml", "iclr", "aaai", "ijcai",
    )
    is_preprint = venue in {"", "arxiv", "biorxiv", "medrxiv"} or "preprint" in publication_type
    peer_reviewed = bool(candidate.get("peer_reviewed"))
    if not peer_reviewed and not is_preprint:
        peer_reviewed = any(marker in publication_type for marker in ("journal", "conference", "proceedings", "article"))
    if any(marker in venue for marker in top_markers) and peer_reviewed:
        tier = "A*"
    elif peer_reviewed:
        tier = "formal"
    elif is_preprint:
        tier = "preprint"
    else:
        tier = "unknown"
    candidate["peer_reviewed"] = peer_reviewed
    candidate["venue_tier"] = tier
    candidate.setdefault("retracted", False)
    candidate.setdefault("retraction_checked", False)
    return candidate


def prioritize_ranked_candidates(ranked: list[tuple[float, list[str], dict[str, Any]]], count: int) -> list[tuple[float, list[str], dict[str, Any]]]:
    if count < 2 or len(ranked) < 2:
        return ranked
    frontier = max(ranked, key=lambda row: (str(row[2].get("published") or ""), row[0]))
    formal = [row for row in ranked if bool(row[2].get("peer_reviewed")) and row is not frontier]
    quality = max(formal, key=lambda row: ({"A*": 2, "formal": 1}.get(str(row[2].get("venue_tier")), 0), row[0])) if formal else None
    ordered = [frontier]
    if quality is not None:
        ordered.append(quality)
    ordered.extend(row for row in ranked if row not in ordered)
    return ordered


def inspect_pdf_bytes(content: bytes) -> dict[str, Any]:
    if not content.startswith(b"%PDF"):
        raise ValueError("downloaded content is not a valid PDF")
    if b"%%EOF" not in content[-4096:]:
        raise ValueError("downloaded PDF is truncated: EOF marker missing")
    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if getattr(reader, "is_encrypted", False):
            try:
                if not reader.decrypt(""):
                    raise ValueError("downloaded PDF is encrypted")
            except Exception as exc:
                raise ValueError("downloaded PDF is encrypted") from exc
        page_count = len(reader.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"downloaded PDF cannot be parsed: {exc}") from exc
    if page_count < 1:
        raise ValueError("downloaded PDF contains no pages")
    return {
        "valid": True,
        "page_count": page_count,
        "bytes": len(content),
        "has_eof": True,
        "parser": f"{PdfReader.__module__}.{PdfReader.__name__}",
    }


def download_pdf(session: requests.Session, url: str, target: Path, max_bytes: int) -> tuple[str, int, dict[str, Any]]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("PDF URL must be public HTTPS")
    response = request(session, url, timeout=(8, 60))
    content_type = str(response.headers.get("content-type") or "").lower()
    content = response.content
    content_length = int(response.headers.get("content-length") or 0)
    if content_length > max_bytes:
        raise ValueError("PDF exceeds configured download limit")
    if len(content) > max_bytes:
        raise ValueError("PDF exceeds configured download limit")
    if "pdf" not in content_type and len(content) < 1024:
        raise ValueError("downloaded content is not a valid PDF")
    validation = inspect_pdf_bytes(content)
    target.write_bytes(content)
    return hashlib.sha256(content).hexdigest(), len(content), validation


def dedupe_key(candidate: dict[str, Any]) -> str:
    return str(candidate.get("doi") or candidate.get("arxiv_id") or normalize_title(candidate.get("title") or "")).lower()


def paper_identity_keys(candidate: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    doi = str(candidate.get("doi") or "").strip().lower()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi).strip().rstrip("./")
    if doi:
        keys.add(f"doi:{doi}")
    arxiv_id = str(candidate.get("arxiv_id") or "").strip().lower()
    arxiv_id = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", arxiv_id)
    arxiv_id = re.sub(r"v\d+$", "", arxiv_id).removesuffix(".pdf")
    if arxiv_id:
        keys.add(f"arxiv:{arxiv_id}")
    title = canonical_title(candidate.get("title") or "")
    if title:
        keys.add(f"title:{title}")
    for field in ("landing_url", "pdf_url"):
        url = normalize_url(candidate.get(field) or "")
        if url:
            keys.add(f"url:{url}")
    return keys


def identity_overlaps(candidate: dict[str, Any], known_keys: set[str]) -> bool:
    keys = paper_identity_keys(candidate)
    if keys & known_keys:
        return True
    title = canonical_title(candidate.get("title") or "")
    if not title:
        return False
    for key in known_keys:
        if not key.startswith("title:"):
            continue
        previous = key.removeprefix("title:")
        if len(previous) < 18 or len(title) < 18:
            continue
        ratio = SequenceMatcher(None, title, previous).ratio()
        shorter, longer = sorted((title, previous), key=len)
        if ratio >= 0.92 or (len(shorter) / len(longer) >= 0.88 and shorter in longer):
            return True
    return False


def valid_pdf(path: Path, *, root: Path | None = None) -> bool:
    try:
        resolved = path.expanduser().resolve()
        if root is not None and not resolved.is_relative_to(root.expanduser().resolve()):
            return False
        if not resolved.is_file() or resolved.stat().st_size < 5:
            return False
        with resolved.open("rb") as handle:
            return handle.read(4) == b"%PDF"
    except OSError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.expanduser().resolve().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def load_existing_papers(run_dir: Path) -> list[dict[str, Any]]:
    manifest = read_manifest(run_dir / "manifest.json")
    papers: list[dict[str, Any]] = []
    identities: set[str] = set()
    hashes: set[str] = set()
    for raw in manifest.get("papers") or []:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        path = Path(str(item.get("pdf_path") or ""))
        keys = paper_identity_keys(item)
        recorded_sha256 = str(item.get("sha256") or "").strip().lower()
        if not valid_pdf(path, root=run_dir) or not keys:
            continue
        actual_sha256 = sha256_file(path)
        if recorded_sha256 and recorded_sha256 != actual_sha256:
            continue
        sha256 = recorded_sha256 or actual_sha256
        if keys & identities or (sha256 and sha256 in hashes):
            continue
        item["pdf_path"] = str(path.expanduser().resolve())
        item["sha256"] = sha256
        item["reused_existing"] = True
        papers.append(item)
        identities.update(keys)
        if sha256:
            hashes.add(sha256)
    return papers


def load_history_state(history_root: Path, current_run_dir: Path) -> tuple[set[str], set[str], int]:
    identities: set[str] = set()
    hashes: set[str] = set()
    manifests = 0
    root = history_root.expanduser().resolve()
    current = current_run_dir.expanduser().resolve()
    if not root.is_dir():
        return identities, hashes, manifests
    for manifest_path in root.rglob("manifest.json"):
        if manifest_path.parent.resolve() == current:
            continue
        manifest = read_manifest(manifest_path)
        if not manifest:
            continue
        manifests += 1
        for paper in manifest.get("papers") or []:
            if not isinstance(paper, dict):
                continue
            identities.update(paper_identity_keys(paper))
            sha256 = str(paper.get("sha256") or "").strip().lower()
            if sha256:
                hashes.add(sha256)
    return identities, hashes, manifests


def manifest_is_complete(papers: list[dict[str, Any]], count: int) -> bool:
    return len(papers) == count * len(TRACKS) and all(
        sum(1 for item in papers if item.get("track") == track) == count
        for track in TRACKS
    )


def cleanup_unreferenced_pdfs(run_dir: Path, papers: list[dict[str, Any]]) -> int:
    keep = {Path(str(item.get("pdf_path") or "")).expanduser().resolve() for item in papers}
    removed = 0
    for track in TRACKS:
        track_dir = run_dir / track
        if not track_dir.is_dir():
            continue
        for path in track_dir.glob("*.pdf"):
            if path.resolve() in keep:
                continue
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def build_source_status(source_counts: dict[str, int], errors: list[str]) -> dict[str, dict[str, Any]]:
    status: dict[str, dict[str, Any]] = {}
    for provider in ("OpenAlex", "Semantic Scholar", "arXiv"):
        provider_errors = [item for item in errors if item.startswith(f"{provider} ")]
        circuit_open = any("circuit open" in item.lower() for item in provider_errors)
        state = "circuit_open" if circuit_open else ("degraded" if provider_errors else "connected")
        status[provider] = {
            "status": state,
            "candidate_count": int(source_counts.get(provider) or 0),
            "error_count": len(provider_errors),
            "last_error": provider_errors[-1] if provider_errors else "",
        }
    return status


def download_failure_reason(exc: Exception) -> str:
    text = str(exc or "").lower()
    if "403" in text:
        return "http_403"
    if "429" in text:
        return "http_429"
    if "timeout" in text or "timed out" in text or "deadline" in text:
        return "timeout"
    if "exceeds configured download limit" in text:
        return "too_large"
    if "not a valid pdf" in text or "pdf url" in text:
        return "not_pdf"
    return "other"


def fetch_track(
    session: requests.Session,
    track: str,
    out_dir: Path,
    count: int,
    mailto: str,
    openalex_api_key: str,
    semantic_scholar_api_key: str,
    max_bytes: int,
    *,
    excluded_keys: set[str] | None = None,
    known_hashes: set[str] | None = None,
    existing: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[str], dict[str, int], dict[str, Any]]:
    errors: list[str] = []
    candidates: dict[str, dict[str, Any]] = {}
    source_counts: dict[str, int] = {"OpenAlex": 0, "Semantic Scholar": 0, "arXiv": 0}
    provider_failures: dict[str, int] = {"OpenAlex": 0, "Semantic Scholar": 0, "arXiv": 0}
    open_circuits: set[str] = set()
    dedup_stats: dict[str, Any] = {"history_skipped": 0, "content_duplicate_skipped": 0, "reused_existing": 0}
    download_attempted = 0
    download_url_attempted = 0
    download_failures: dict[str, int] = {}
    excluded = excluded_keys if excluded_keys is not None else set()
    hashes = known_hashes if known_hashes is not None else set()
    today = date.today()
    spec = TRACKS[track]
    deadline = getattr(session, "_agi_deadline", None)
    timed_out = False
    # A force-new run may have already consumed the newest lawful OA papers.
    # Continue into older, still relevant literature instead of failing after a
    # single publisher URL is blocked. Ranking still strongly favors recency.
    for days in (30, 365, 730, 1825, 3650):
        if isinstance(deadline, (int, float)) and time.monotonic() >= deadline:
            errors.append(f"Discovery {track}: paper discovery deadline exceeded")
            break
        from_date = today - timedelta(days=days)
        providers = (
            ("OpenAlex", lambda: search_openalex(session, spec["queries"], from_date, mailto, openalex_api_key)),
            ("Semantic Scholar", lambda: search_semantic_scholar(session, spec["semantic_query"], from_date, semantic_scholar_api_key)),
            ("arXiv", lambda: search_arxiv(session, spec["arxiv"], from_date)),
        )
        for provider, loader in providers:
            if isinstance(deadline, (int, float)) and time.monotonic() >= deadline:
                errors.append(f"Discovery {track}: paper discovery deadline exceeded")
                timed_out = True
                break
            if provider in open_circuits:
                continue
            try:
                found = loader()
                provider_failures[provider] = 0
                source_counts[provider] = source_counts.get(provider, 0) + len(found)
                for item in found:
                    identity = paper_identity_keys(item)
                    if identity_overlaps(item, excluded):
                        dedup_stats["history_skipped"] += 1
                        continue
                    item = enrich_unpaywall(session, item, mailto)
                    identity = paper_identity_keys(item)
                    if identity_overlaps(item, excluded):
                        dedup_stats["history_skipped"] += 1
                        continue
                    key = dedupe_key(item)
                    if key and item.get("pdf_url") and key not in candidates:
                        candidates[key] = item
            except Exception as exc:
                provider_failures[provider] += 1
                errors.append(f"{provider} {track} {days}d: {exc}")
                if provider_failures[provider] >= 2:
                    open_circuits.add(provider)
                    errors.append(f"{provider} {track}: circuit open after {provider_failures[provider]} consecutive failures")
            if provider == "Semantic Scholar":
                time.sleep(1.0)
            if provider == "arXiv":
                time.sleep(3.0)
            if isinstance(deadline, (int, float)) and time.monotonic() >= deadline:
                errors.append(f"Discovery {track}: paper discovery deadline exceeded")
                timed_out = True
                break
        if timed_out:
            break
        eligible = [item for item in candidates.values() if candidate_score(track, item, today)[0] >= 0]
        if len(eligible) >= max(count * 6, 8):
            break

    ranked = []
    for item in candidates.values():
        value, reasons = candidate_score(track, item, today)
        if value >= 0:
            ranked.append((value, reasons, item))
    ranked.sort(key=lambda row: (row[0], str(row[2].get("published") or "")), reverse=True)
    ranked = prioritize_ranked_candidates(ranked, count)
    merged_candidate_count = len(candidates)

    selected = []
    for raw in existing or []:
        if raw.get("track") != track or len(selected) >= count:
            continue
        item = dict(raw)
        path = Path(str(item.get("pdf_path") or ""))
        keys = paper_identity_keys(item)
        sha256 = str(item.get("sha256") or "").strip().lower()
        if not valid_pdf(path, root=out_dir) or not keys:
            continue
        item["reused_existing"] = True
        selected.append(item)
        excluded.update(keys)
        if sha256:
            hashes.add(sha256)
        dedup_stats["reused_existing"] += 1
    track_dir = out_dir / track
    track_dir.mkdir(parents=True, exist_ok=True)
    for value, reasons, item in ranked:
        if len(selected) >= count:
            break
        identity = paper_identity_keys(item)
        if identity_overlaps(item, excluded):
            continue
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(item.get("title") or "paper")).strip("-")[:72]
        target = track_dir / f".{len(selected) + 1:02d}-{slug or 'paper'}.download.pdf"
        download_attempted += 1
        try:
            sha256 = ""
            size = 0
            downloaded_url = ""
            pdf_validation: dict[str, Any] = {}
            url_errors: list[tuple[str, Exception]] = []
            for pdf_url in candidate_pdf_urls(item):
                download_url_attempted += 1
                try:
                    download_result = download_pdf(session, pdf_url, target, max_bytes)
                    sha256, size = download_result[:2]
                    if len(download_result) >= 3 and isinstance(download_result[2], dict):
                        pdf_validation = dict(download_result[2])
                    downloaded_url = pdf_url
                    break
                except Exception as url_exc:
                    url_errors.append((pdf_url, url_exc))
                    target.unlink(missing_ok=True)
            if not downloaded_url:
                if not url_errors:
                    raise ValueError("no lawful public PDF URL available")
                detail = "; ".join(f"{urlparse(url).hostname}: {url_exc}" for url, url_exc in url_errors)
                raise RuntimeError(detail)
            if sha256.lower() in hashes:
                target.unlink(missing_ok=True)
                dedup_stats["content_duplicate_skipped"] += 1
                continue
            addressed_target = track_dir / f"{sha256.lower()}.pdf"
            if addressed_target.exists():
                target.unlink(missing_ok=True)
            else:
                target.replace(addressed_target)
            record = {
                "track": track,
                **item,
                "pdf_url": downloaded_url,
                "pdf_path": str(addressed_target),
                "sha256": sha256,
                "bytes": size,
                "pdf_validation": pdf_validation or {"valid": True, "parser": "external_test_double"},
                "selection_score": round(value, 2),
                "selection_reasons": reasons,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "reused_existing": False,
            }
            selected.append(record)
            excluded.update(paper_identity_keys(record))
            hashes.add(sha256.lower())
        except Exception as exc:
            reason = download_failure_reason(exc)
            download_failures[reason] = download_failures.get(reason, 0) + 1
            errors.append(f"PDF {item.get('provider_id') or item.get('title')}: {exc}")
            target.unlink(missing_ok=True)
    dedup_stats["funnel"] = {
        "track": track,
        "requested": int(count),
        "provider_found": dict(source_counts),
        "provider_errors": dict(provider_failures),
        "circuits_open": sorted(open_circuits),
        "merged_unique": merged_candidate_count,
        "history_skipped": int(dedup_stats.get("history_skipped") or 0),
        "topically_eligible": len(ranked),
        "topic_or_quality_rejected": max(0, merged_candidate_count - len(ranked)),
        "download_attempted": download_attempted,
        "download_url_attempted": download_url_attempted,
        "download_succeeded": sum(1 for item in selected if not bool(item.get("reused_existing"))),
        "download_failures": download_failures,
        "content_duplicate_skipped": int(dedup_stats.get("content_duplicate_skipped") or 0),
        "reused_existing": int(dedup_stats.get("reused_existing") or 0),
        "selected": len(selected),
        "complete": len(selected) == count,
    }
    return selected, errors, source_counts, dedup_stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="papers")
    parser.add_argument("--run-dir", default="", help="Immutable task output directory; overrides output-root/date")
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--per-track", type=int, default=2)
    parser.add_argument("--mailto", default="")
    parser.add_argument("--openalex-api-key", default="")
    parser.add_argument("--semantic-scholar-api-key", default="")
    parser.add_argument("--max-download-mb", type=int, default=40)
    parser.add_argument("--history-root", default="", help="Skip papers present in earlier manifests under this per-user root")
    args = parser.parse_args()

    output_root = Path(args.output_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else output_root / args.date
    run_dir.mkdir(parents=True, exist_ok=True)
    per_track = max(1, args.per_track)
    existing = load_existing_papers(run_dir)
    if manifest_is_complete(existing, per_track):
        removed = cleanup_unreferenced_pdfs(run_dir, existing)
        manifest_path = run_dir / "manifest.json"
        manifest = read_manifest(manifest_path)
        manifest.update({
            "papers": existing,
            "complete": True,
            "deduplication": {
                "reused_current_run": len(existing),
                "history_skipped": 0,
                "content_duplicate_skipped": 0,
                "history_manifests_scanned": 0,
                "stale_files_removed": removed,
                "network_downloads": 0,
            },
        })
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(manifest_path)
        return 0

    history_root = Path(args.history_root).expanduser().resolve() if args.history_root else output_root
    excluded_keys, known_hashes, history_manifest_count = load_history_state(history_root, run_dir)
    session = requests.Session()
    papers: list[dict[str, Any]] = []
    errors: list[str] = []
    source_counts: dict[str, int] = {}
    track_funnels: dict[str, dict[str, Any]] = {}
    deduplication = {
        "reused_current_run": 0,
        "history_skipped": 0,
        "content_duplicate_skipped": 0,
        "history_manifests_scanned": history_manifest_count,
        "stale_files_removed": 0,
        "network_downloads": 0,
    }
    for track in TRACKS:
        track_timeout = max(60, int(os.environ.get("AGI_PAPER_DISCOVERY_TRACK_TIMEOUT") or 180))
        session._agi_deadline = time.monotonic() + track_timeout
        items, track_errors, counts, track_dedup = fetch_track(
            session, track, run_dir, per_track, args.mailto,
            args.openalex_api_key, args.semantic_scholar_api_key,
            max(1, args.max_download_mb) * 1024 * 1024,
            excluded_keys=excluded_keys,
            known_hashes=known_hashes,
            existing=existing,
        )
        papers.extend(items)
        errors.extend(track_errors)
        for provider, count in counts.items():
            source_counts[provider] = source_counts.get(provider, 0) + count
        deduplication["reused_current_run"] += int(track_dedup.get("reused_existing") or 0)
        deduplication["history_skipped"] += int(track_dedup.get("history_skipped") or 0)
        deduplication["content_duplicate_skipped"] += int(track_dedup.get("content_duplicate_skipped") or 0)
        track_funnels[track] = dict(track_dedup.get("funnel") or {})
    session._agi_deadline = None
    deduplication["network_downloads"] = sum(1 for item in papers if not bool(item.get("reused_existing")))
    deduplication["stale_files_removed"] = cleanup_unreferenced_pdfs(run_dir, papers)
    manifest = {
        "date": args.date,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_chain": ["OpenAlex", "Semantic Scholar", "arXiv", "Unpaywall"],
        "source_candidate_counts": source_counts,
        "source_status": build_source_status(source_counts, errors),
        "discovery_funnel": track_funnels,
        "papers": papers,
        "errors": errors,
        "deduplication": deduplication,
        "complete": manifest_is_complete(papers, per_track),
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(manifest_path)
    if not manifest["complete"]:
        print("Warning: fewer than requested lawful PDFs were downloaded; inspect manifest errors.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
