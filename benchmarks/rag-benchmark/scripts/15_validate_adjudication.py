#!/usr/bin/env python3
"""Validate final Qrel adjudication and prepare full-text retries when needed."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
FIELDS = {"qid", "adjudicator", "adjudication", "final_relevant_chunks_json", "notes"}


def load_jsonl(path: Path, *, key: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_key = str(row.get(key) or "").strip()
            if not row_key or row_key in rows:
                raise ValueError(f"{path}:{line_number}: invalid or duplicate {key}: {row_key!r}")
            rows[row_key] = row
    return rows


def _allowed_labels(evidence: dict[str, Any]) -> dict[str, int]:
    return {
        str(item["chunk_id"]): int(float(item["grade"]))
        for item in evidence.get("current_labels") or []
        if float(item.get("grade") or 0) > 0
    }


def validate_adjudication(
    path: Path, evidence: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    parsed: dict[str, dict[str, Any]] = {}
    issues: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_fields = sorted(FIELDS - set(reader.fieldnames or []))
        if missing_fields:
            raise ValueError(f"{path} missing fields: {missing_fields}")
        for line_number, source in enumerate(reader, 2):
            qid = str(source.get("qid") or "").strip()
            row_issues: list[dict[str, Any]] = []
            if not qid or qid not in evidence:
                row_issues.append({"severity": "error", "code": "unknown_qid"})
            if qid in parsed:
                row_issues.append({"severity": "error", "code": "duplicate_qid"})
            adjudicator = str(source.get("adjudicator") or "").strip()
            if not adjudicator:
                row_issues.append({"severity": "error", "code": "missing_adjudicator"})
            status = str(source.get("adjudication") or "").strip().lower()
            if status not in {"resolved", "needs_full_text"}:
                row_issues.append({"severity": "error", "code": "invalid_adjudication"})

            labels: dict[str, int] = {}
            try:
                raw = json.loads(str(source.get("final_relevant_chunks_json") or ""))
                if not isinstance(raw, dict):
                    raise ValueError("final labels must be a JSON object")
                if not raw:
                    row_issues.append({"severity": "error", "code": "empty_labels"})
                for chunk_id, grade in raw.items():
                    value = float(grade)
                    if value not in {1.0, 2.0}:
                        row_issues.append({
                            "severity": "error", "code": "invalid_grade",
                            "detail": f"{chunk_id}:{grade}",
                        })
                    else:
                        labels[str(chunk_id)] = int(value)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                row_issues.append({
                    "severity": "error", "code": "invalid_labels_json", "detail": str(exc)
                })

            if qid in evidence:
                allowed = _allowed_labels(evidence[qid])
                for chunk_id in sorted(set(labels) - set(allowed)):
                    row_issues.append({
                        "severity": "error", "code": "chunk_not_in_evidence", "detail": chunk_id
                    })
            parsed[qid] = {
                "qid": qid,
                "adjudicator": adjudicator,
                "adjudication": status,
                "labels": labels,
                "notes": str(source.get("notes") or "").strip(),
                "valid": not any(item["severity"] == "error" for item in row_issues),
            }
            issues.extend({"qid": qid, "line_number": line_number, **item} for item in row_issues)

    for qid in sorted(set(parsed) - set(evidence)):
        issues.append({"qid": qid, "severity": "error", "code": "unexpected_qid"})
    for qid in sorted(set(evidence) - set(parsed)):
        issues.append({"qid": qid, "severity": "error", "code": "missing_qid"})
    return parsed, issues


def build_full_text_retry(
    unresolved: list[dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
    documents: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    output = []
    for row in unresolved:
        source = evidence[row["qid"]]
        doc_ids = sorted({str(item.get("doc_id") or "") for item in source.get("current_labels") or []})
        output.append({
            "qid": row["qid"],
            "query": source.get("query") or "",
            "reference_answer": source.get("reference_answer") or "",
            "reviewer_a": source.get("reviewer_a") or {},
            "reviewer_b": source.get("reviewer_b") or {},
            "provisional_final_relevant_chunks": row["labels"],
            "previous_notes": row["notes"],
            "full_documents": [
                {
                    "doc_id": doc_id,
                    "title": documents.get(doc_id, {}).get("title") or "",
                    "source_path": documents.get(doc_id, {}).get("source_path") or "",
                    "source_url": documents.get(doc_id, {}).get("source_url") or "",
                    "text": documents.get(doc_id, {}).get("text") or "",
                }
                for doc_id in doc_ids
            ],
        })
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adjudication", required=True)
    parser.add_argument(
        "--evidence", default="results/review/v2_20/validated_retry/adjudication_evidence.jsonl"
    )
    parser.add_argument("--documents", default="data/corpus/documents.jsonl")
    parser.add_argument("--output-dir", default="results/review/v2_20/final_adjudication")
    args = parser.parse_args()
    resolve = lambda value: Path(value) if Path(value).is_absolute() else ROOT / value
    evidence = load_jsonl(resolve(args.evidence), key="qid")
    parsed, issues = validate_adjudication(resolve(args.adjudication), evidence)
    errors = [item for item in issues if item["severity"] == "error"]
    unresolved = [row for row in parsed.values() if row["adjudication"] == "needs_full_text"]
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "row_count": len(parsed),
        "expected_count": len(evidence),
        "status_counts": dict(sorted(Counter(row["adjudication"] for row in parsed.values()).items())),
        "error_count": len(errors),
        "issues": issues,
        "unresolved_qids": sorted(row["qid"] for row in unresolved),
        "ready_to_apply": not errors and not unresolved and set(parsed) == set(evidence),
    }
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if unresolved:
        documents = load_jsonl(resolve(args.documents), key="doc_id")
        retry = build_full_text_retry(unresolved, evidence, documents)
        (output_dir / "full_text_retry.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in retry),
            encoding="utf-8",
        )
        with (output_dir / "full_text_retry_template.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            fields = ["qid", "adjudicator", "adjudication", "final_relevant_chunks_json", "notes"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in unresolved:
                writer.writerow({
                    "qid": row["qid"], "adjudicator": row["adjudicator"],
                    "adjudication": "", "final_relevant_chunks_json": json.dumps(
                        row["labels"], ensure_ascii=False, sort_keys=True
                    ), "notes": row["notes"],
                })
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["ready_to_apply"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
