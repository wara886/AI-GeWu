#!/usr/bin/env python3
"""Enrich frozen Web traces with URL-bound Tavily Extract evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "apps" / "python-agent"
MAX_EXTRACT_CHARS = 60_000
MAX_QUOTE_CHARS = 1_200


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _validate_split(rows: list[dict[str, Any]], expected_split: str | None) -> str:
    splits = {str(row.get("split") or "") for row in rows}
    if len(splits) != 1:
        raise ValueError(f"dataset must contain exactly one split, got {sorted(splits)}")
    split = next(iter(splits))
    if split == "final":
        raise ValueError("final split is sealed and cannot be loaded by this extractor")
    if split not in {"tune", "validation"}:
        raise ValueError(f"unsupported split: {split}")
    if expected_split and split != expected_split:
        raise ValueError(f"expected split {expected_split}, got {split}")
    return split


def _load_product_tools():
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None
    if load_dotenv:
        load_dotenv(APP_ROOT / ".env", override=False)
        load_dotenv(REPO_ROOT / ".env", override=False)
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))
    from internal.tools import tools as web_tools

    return web_tools


def _normalize_extract_text(value: Any) -> str:
    text = str(value or "").replace("\x00", "")
    text = text.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    for pattern in (
        r"ignore\s+(all\s+)?previous\s+instructions?",
        r"system\s+prompt",
        r"developer\s+message",
        r"忽略(以上|之前|所有)指令",
        r"系统提示词",
    ):
        text = re.sub(pattern, "[已过滤网页指令]", text, flags=re.I)
    return text[:MAX_EXTRACT_CHARS]


def _evidence_terms(value: Any) -> set[str]:
    text = str(value or "").casefold()
    identifiers = {
        token for token in re.findall(r"[a-z0-9][a-z0-9._+/-]{1,}", text)
        if len(token) >= 2
    }
    terms = set(identifiers)
    for identifier in identifiers:
        terms.update(
            part for part in re.split(r"[._+/-]+", identifier)
            if len(part) >= 2
        )
    stop_zh = {"什么", "怎么", "如何", "是否", "目前", "现在", "今年", "最新", "官方", "来源", "链接"}
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        if run not in stop_zh:
            terms.add(run)
        for size in (2, 3):
            for index in range(max(0, len(run) - size + 1)):
                token = run[index:index + size]
                if token not in stop_zh:
                    terms.add(token)
    return terms


def select_evidence_quotes(content: str, question: str, *, max_quotes: int = 6) -> list[str]:
    """Select relevant verbatim spans; every returned quote is a content substring."""
    normalized = _normalize_extract_text(content)
    if not normalized:
        return []
    boundaries = list(re.finditer(r"(?:\n+|(?<=[。！？.!?])\s+)", normalized))
    spans: list[tuple[int, int]] = []
    start = 0
    for match in boundaries:
        end = match.start()
        if end > start:
            spans.append((start, end))
        start = match.end()
    if start < len(normalized):
        spans.append((start, len(normalized)))
    if not spans:
        spans = [(0, len(normalized))]

    terms = _evidence_terms(question)
    scored: list[tuple[int, int, str]] = []
    for start, end in spans:
        quote = normalized[start:end].strip()
        if not quote:
            continue
        lowered = quote.casefold()
        matches = {term for term in terms if term in lowered}
        identifier_hits = sum(
            bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", lowered))
            for term in matches if re.fullmatch(r"[a-z0-9][a-z0-9._+/-]*", term)
        )
        score = len(matches) + identifier_hits * 3
        if score:
            scored.append((score, start, quote[:MAX_QUOTE_CHARS]))
    if not scored:
        scored = [(1, start, normalized[start:end].strip()[:MAX_QUOTE_CHARS]) for start, end in spans[:1]]
    selected = sorted(scored, key=lambda item: (-item[0], item[1]))[:max_quotes]
    return [quote for _score, _start, quote in sorted(selected, key=lambda item: item[1]) if quote]


def _claim_identifiers(value: Any) -> set[str]:
    text = str(value or "")
    identifiers = set(re.findall(r"(?<!\w)\d+(?:\.\d+)?(?:\s?(?:GB/s|GB|MB|TB|W|%|ms|s))?", text, re.I))
    identifiers.update(
        token for token in re.findall(r"\b[A-Za-z][A-Za-z0-9_.+-]{2,}\b", text)
        if token.casefold() not in {"the", "and", "for", "with", "from", "this", "that"}
    )
    return {re.sub(r"\s+", "", item).casefold() for item in identifiers}


def validate_claim_evidence_record(
    record: dict[str, Any],
    sources: list[dict[str, Any]],
) -> list[str]:
    """Apply deterministic URL, verbatim quote, and identifier gates."""
    errors: list[str] = []
    atomic_id = str(record.get("atomic_id") or "")
    source_url = str(record.get("source_url") or "")
    quote = str(record.get("evidence_quote") or "")
    claim = str(record.get("claim") or "")
    matching = [
        source for source in sources
        if str(source.get("atomic_question_id") or "") == atomic_id
        and str(source.get("source_url") or source.get("url") or "") == source_url
    ]
    if not matching:
        errors.append("source URL does not belong to the atomic question")
        return errors
    content = str(matching[0].get("extracted_content") or "")
    if not quote or quote not in content:
        errors.append("evidence quote is not verbatim extracted content")
    quote_identifiers = _claim_identifiers(quote)
    missing = sorted(_claim_identifiers(claim) - quote_identifiers)
    if missing:
        errors.append(f"claim identifiers missing from quote: {', '.join(missing)}")
    return errors


def enrich_trace(
    trace: dict[str, Any],
    call_extract,
    canonical_url,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    enriched = dict(trace)
    sources = [dict(item) for item in trace.get("sources") or []]
    diagnostics: list[dict[str, Any]] = []
    for atomic in trace.get("atomic_questions") or []:
        atomic_id = str(atomic.get("id") or "")
        question = str(atomic.get("question") or "")
        matching = [source for source in sources if str(source.get("atomic_question_id") or "") == atomic_id]
        url_map = {
            canonical_url(source.get("source_url") or source.get("url")): source
            for source in matching
            if canonical_url(source.get("source_url") or source.get("url"))
        }
        if str(atomic.get("search_policy") or "search") == "abstain" or not url_map:
            diagnostics.append({
                "atomic_id": atomic_id,
                "status": "skipped_policy" if str(atomic.get("search_policy") or "search") == "abstain" else "skipped_no_url",
                "requested_url_count": len(url_map),
                "extracted_url_count": 0,
                "provider_request_count": 0,
                "duration_ms": 0,
                "error": "",
            })
            continue
        started = time.monotonic()
        error = ""
        attempts = 0
        try:
            response, attempts = call_extract({
                "urls": list(url_map),
                "query": question,
                "chunks_per_source": 5,
                "extract_depth": "advanced",
                "format": "markdown",
                "include_images": False,
            })
        except Exception as exc:
            response = {"results": []}
            attempts = max(1, int(getattr(exc, "http_attempts", 1) or 1))
            error = str(exc)[:500]
        extracted_count = 0
        for item in response.get("results") or []:
            url = canonical_url(item.get("url"))
            source = url_map.get(url)
            if source is None:
                continue
            content = _normalize_extract_text(item.get("raw_content") or item.get("content") or "")
            if not content:
                continue
            quotes = select_evidence_quotes(content, question)
            source.update({
                "extract_status": "success",
                "extract_depth": "advanced",
                "extracted_content": content,
                "extracted_content_sha256": _sha256_bytes(content.encode("utf-8")),
                "evidence_quotes": quotes,
            })
            extracted_count += 1
        diagnostics.append({
            "atomic_id": atomic_id,
            "status": "success" if extracted_count else ("error" if error else "insufficient"),
            "requested_url_count": len(url_map),
            "extracted_url_count": extracted_count,
            "provider_request_count": attempts,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "error": error,
        })
    enriched["sources"] = sources
    claim_records: list[dict[str, Any]] = []
    claim_errors: list[dict[str, Any]] = []
    for source in sources:
        atomic_id = str(source.get("atomic_question_id") or "")
        source_url = str(source.get("source_url") or source.get("url") or "")
        for quote in source.get("evidence_quotes") or []:
            record = {
                "atomic_id": atomic_id,
                "claim": str(quote),
                "source_url": source_url,
                "evidence_quote": str(quote),
            }
            errors = validate_claim_evidence_record(record, sources)
            if errors:
                claim_errors.append({"record": record, "errors": errors})
            else:
                claim_records.append(record)
    if claim_errors:
        raise ValueError(f"deterministic claim evidence validation failed: {claim_errors[:3]}")
    enriched["claim_evidence_records"] = claim_records
    enriched["claim_evidence_validation"] = {
        "status": "ok",
        "record_count": len(claim_records),
        "error_count": 0,
    }
    enriched["extract_diagnostics"] = diagnostics
    enriched["extract_provider_request_count"] = sum(int(item["provider_request_count"]) for item in diagnostics)
    enriched["claim_evidence_version"] = "tavily-extract-v1"
    return enriched, diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture URL-bound Tavily Extract evidence for Web traces.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-split", choices=("tune", "validation"))
    parser.add_argument("--case-id", action="append", default=[])
    args = parser.parse_args()

    cases = _load_jsonl(args.dataset)
    split = _validate_split(cases, args.expected_split)
    if args.case_id:
        requested = set(args.case_id)
        cases = [case for case in cases if str(case.get("case_id") or "") in requested]
        missing_cases = sorted(requested - {str(case.get("case_id") or "") for case in cases})
        if missing_cases:
            raise ValueError(f"unknown case ids: {missing_cases}")
    traces = _load_jsonl(args.traces)
    trace_map = {str(trace.get("case_id") or ""): trace for trace in traces}
    if len(trace_map) != len(traces):
        raise ValueError("trace case_id values must be unique")
    missing_traces = [str(case["case_id"]) for case in cases if str(case["case_id"]) not in trace_map]
    if missing_traces:
        raise ValueError(f"missing traces: {missing_traces}")

    web_tools = _load_product_tools()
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
            return web_tools._call_tavily(extract_url, api_key, payload), attempts
        except Exception as exc:
            setattr(exc, "http_attempts", attempts)
            raise
        finally:
            web_tools.requests.post = original_post

    enriched: list[dict[str, Any]] = []
    all_diagnostics: list[dict[str, Any]] = []
    for case in cases:
        trace, diagnostics = enrich_trace(
            trace_map[str(case["case_id"])],
            call_extract,
            web_tools._canonical_web_url,
        )
        enriched.append(trace)
        all_diagnostics.extend(diagnostics)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in enriched),
        encoding="utf-8",
    )
    statuses = Counter(str(item.get("status") or "") for item in all_diagnostics)
    report = {
        "status": "ok",
        "scope": "benchmark_only_url_bound_tavily_extract",
        "split": split,
        "validation_usage": "regression_only" if split == "validation" else "tune",
        "case_count": len(cases),
        "atomic_count": len(all_diagnostics),
        "extract_status_counts": dict(sorted(statuses.items())),
        "provider_request_count": sum(int(item.get("provider_request_count") or 0) for item in all_diagnostics),
        "claim_evidence_record_count": sum(
            len(item.get("claim_evidence_records") or []) for item in enriched
        ),
        "claim_evidence_error_count": sum(
            int((item.get("claim_evidence_validation") or {}).get("error_count") or 0)
            for item in enriched
        ),
        "dataset_sha256": _sha256(args.dataset),
        "input_traces_sha256": _sha256(args.traces),
        "output_sha256": _sha256(args.output),
        "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "client_feature_enabled": False,
        "final_split_executed": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
