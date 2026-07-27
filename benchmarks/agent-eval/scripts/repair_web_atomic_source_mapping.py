#!/usr/bin/env python3
"""Backfill clearly misassigned same-case evidence across atomic questions."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _validate_split(rows: list[dict[str, Any]], expected: str | None) -> str:
    splits = {str(row.get("split") or "") for row in rows}
    if len(splits) != 1:
        raise ValueError(f"dataset must contain exactly one split, got {sorted(splits)}")
    split = next(iter(splits))
    if split == "final":
        raise ValueError("final split is sealed and cannot be loaded by this repair")
    if split not in {"tune", "validation"}:
        raise ValueError(f"unsupported split: {split}")
    if expected and split != expected:
        raise ValueError(f"expected split {expected}, got {split}")
    return split


def _terms(value: Any) -> set[str]:
    text = str(value or "").casefold()
    for marker in ("是什么", "怎么", "如何", "是否", "多少", "分别"):
        text = text.replace(marker, "")
    terms = {
        token for token in re.findall(r"[a-z0-9][a-z0-9._+-]{1,}", text)
        if len(token) >= 2
    }
    stop = {"什么", "怎么", "如何", "是否", "目前", "现在", "官方", "来源", "多少", "分别"}
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for size in (2, 3):
            for index in range(max(0, len(run) - size + 1)):
                token = run[index:index + size]
                if token not in stop:
                    terms.add(token)
    return terms


def _source_text(source: dict[str, Any]) -> str:
    return " ".join([
        str(source.get("title") or ""),
        str(source.get("content") or ""),
        str(source.get("extracted_content") or ""),
        " ".join(str(item) for item in source.get("evidence_quotes") or []),
    ]).casefold()


def _coverage(question: str, source: dict[str, Any]) -> float:
    terms = _terms(question)
    if not terms:
        return 0.0
    content = _source_text(source)
    return sum(term in content for term in terms) / len(terms)


def _answer_signal(question: str, source: dict[str, Any]) -> bool:
    text = _source_text(source)
    lowered = str(question or "").casefold()
    if any(marker in lowered for marker in ("成绩", "价格", "费用", "年龄", "日期", "时间", "版本", "比分")):
        return bool(re.search(r"\d", text))
    return True


def repair_trace(trace: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    result = dict(trace)
    sources = [dict(item) for item in trace.get("sources") or []]
    questions = list(trace.get("atomic_questions") or [])
    mappings: list[dict[str, Any]] = []
    for question in questions:
        target_id = str(question.get("id") or "")
        text = str(question.get("question") or "")
        own = [source for source in sources if str(source.get("atomic_question_id") or "") == target_id]
        foreign = [source for source in sources if str(source.get("atomic_question_id") or "") != target_id]
        own_best = max((_coverage(text, source) for source in own), default=0.0)
        scored = sorted(
            (
                (_coverage(text, source), source)
                for source in foreign
                if _answer_signal(text, source)
            ),
            key=lambda item: (-item[0], str(item[1].get("source_url") or "")),
        )
        if own_best >= 0.55:
            continue
        selected = [
            (score, source) for score, source in scored
            if score >= 0.65 and score >= own_best + 0.25
        ][:2]
        existing_urls = {
            str(source.get("source_url") or source.get("url") or "") for source in own
        }
        for score, source in selected:
            url = str(source.get("source_url") or source.get("url") or "")
            if not url or url in existing_urls:
                continue
            duplicate = dict(source)
            duplicate.update({
                "atomic_question_id": target_id,
                "subquery": text,
                "evidence_reassigned_from": str(source.get("atomic_question_id") or ""),
                "evidence_mapping_method": "same_case_lexical_backfill_v1",
                "evidence_mapping_score": round(score, 6),
            })
            sources.append(duplicate)
            existing_urls.add(url)
            mappings.append({
                "target_atomic_id": target_id,
                "source_atomic_id": str(source.get("atomic_question_id") or ""),
                "source_url": url,
                "target_question": text,
                "target_existing_best_score": round(own_best, 6),
                "mapping_score": round(score, 6),
            })

    claim_records = list(trace.get("claim_evidence_records") or [])
    for mapping in mappings:
        for record in trace.get("claim_evidence_records") or []:
            if (
                str(record.get("atomic_id") or "") == mapping["source_atomic_id"]
                and str(record.get("source_url") or "") == mapping["source_url"]
            ):
                duplicate = dict(record)
                duplicate["atomic_id"] = mapping["target_atomic_id"]
                duplicate["evidence_reassigned_from"] = mapping["source_atomic_id"]
                duplicate["evidence_mapping_method"] = "same_case_lexical_backfill_v1"
                claim_records.append(duplicate)
    result["sources"] = sources
    result["claim_evidence_records"] = claim_records
    result["atomic_source_mapping_repairs"] = mappings
    result["atomic_source_mapping_version"] = "same-case-lexical-backfill-v1"
    return result, mappings


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair obvious same-case atomic source mapping gaps.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-split", choices=("tune", "validation"))
    args = parser.parse_args()
    cases = _load_jsonl(args.dataset)
    split = _validate_split(cases, args.expected_split)
    case_ids = {str(item.get("case_id") or "") for item in cases}
    traces = _load_jsonl(args.traces)
    if {str(item.get("case_id") or "") for item in traces} != case_ids:
        raise ValueError("trace case ids must exactly match dataset case ids")
    repaired: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    mapped_cases: list[str] = []
    for trace in traces:
        row, row_mappings = repair_trace(trace)
        repaired.append(row)
        if row_mappings:
            mapped_cases.append(str(trace.get("case_id") or ""))
            mappings.extend({"case_id": str(trace.get("case_id") or ""), **item} for item in row_mappings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in repaired),
        encoding="utf-8",
    )
    report = {
        "status": "ok",
        "scope": "benchmark_only_same_case_atomic_source_mapping_repair",
        "split": split,
        "case_count": len(cases),
        "mapped_case_ids": sorted(set(mapped_cases)),
        "mapping_count": len(mappings),
        "mappings": mappings,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(args.traces.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "client_feature_enabled": False,
        "final_split_executed": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
