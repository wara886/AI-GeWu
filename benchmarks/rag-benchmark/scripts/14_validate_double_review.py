#!/usr/bin/env python3
"""Validate two independent v2.20 Qrel reviews without mutating frozen labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict


ROOT = Path(__file__).resolve().parent.parent


def load_evidence(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid") or "")
            if not qid or qid in rows:
                raise ValueError(f"evidence contains invalid or duplicate qid: {qid!r}")
            rows[qid] = row
    return rows


def _normalized_current_labels(row: Dict[str, Any]) -> Dict[str, int]:
    return {
        str(label["chunk_id"]): int(float(label["grade"]))
        for label in row.get("current_labels") or []
        if float(label.get("grade") or 0) > 0
    }


def load_review(
    path: Path,
    evidence: Dict[str, Dict[str, Any]],
    *,
    reviewer_suffix: str,
    required_qids: set[str] | None = None,
) -> tuple[Dict[str, Dict[str, Any]], list[Dict[str, Any]]]:
    reviewer_field = f"reviewer_{reviewer_suffix}"
    decision_field = f"decision_{reviewer_suffix}"
    labels_field = f"labels_{reviewer_suffix}_json"
    notes_field = f"notes_{reviewer_suffix}"
    required = {"qid", reviewer_field, decision_field, labels_field, notes_field}
    parsed: Dict[str, Dict[str, Any]] = {}
    issues: list[Dict[str, Any]] = []

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_fields = sorted(required - set(reader.fieldnames or []))
        if missing_fields:
            raise ValueError(f"{path} missing fields: {missing_fields}")
        for line_number, source in enumerate(reader, start=2):
            qid = str(source.get("qid") or "").strip()
            row_issues: list[Dict[str, str]] = []
            if not qid or qid not in evidence:
                row_issues.append({"severity": "error", "code": "unknown_qid"})
            if qid in parsed:
                row_issues.append({"severity": "error", "code": "duplicate_qid"})

            reviewer = str(source.get(reviewer_field) or "").strip()
            if not reviewer:
                row_issues.append({"severity": "error", "code": "missing_reviewer"})
            decision = str(source.get(decision_field) or "").strip().lower()
            if decision not in {"accept", "change"}:
                row_issues.append({"severity": "error", "code": "invalid_decision"})

            labels: Dict[str, int] = {}
            try:
                raw_labels = json.loads(str(source.get(labels_field) or ""))
                if isinstance(raw_labels, dict):
                    label_items = list(raw_labels.items())
                elif isinstance(raw_labels, list):
                    label_items = []
                    seen_ids: set[str] = set()
                    for item in raw_labels:
                        if not isinstance(item, dict) or "chunk_id" not in item or "grade" not in item:
                            raise ValueError("label list entries require chunk_id and grade")
                        chunk_id = str(item["chunk_id"])
                        if chunk_id in seen_ids:
                            row_issues.append({
                                "severity": "error",
                                "code": "duplicate_chunk_id",
                                "detail": chunk_id,
                            })
                            continue
                        seen_ids.add(chunk_id)
                        label_items.append((chunk_id, item["grade"]))
                    row_issues.append({
                        "severity": "warning",
                        "code": "labels_list_normalized",
                    })
                else:
                    raise ValueError("labels must be an object or a chunk_id/grade list")
                for chunk_id, grade in label_items:
                    normalized_grade = float(grade)
                    if normalized_grade not in {1.0, 2.0}:
                        row_issues.append({
                            "severity": "error",
                            "code": "invalid_grade",
                            "detail": f"{chunk_id}:{grade}",
                        })
                        continue
                    labels[str(chunk_id)] = int(normalized_grade)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                row_issues.append({
                    "severity": "error",
                    "code": "invalid_labels_json",
                    "detail": str(exc),
                })

            if qid in evidence:
                allowed = _normalized_current_labels(evidence[qid])
                for chunk_id in sorted(set(labels) - set(allowed)):
                    row_issues.append({
                        "severity": "error",
                        "code": "chunk_not_in_evidence",
                        "detail": chunk_id,
                    })
                expected_decision = "accept" if labels == allowed else "change"
                if decision in {"accept", "change"} and decision != expected_decision:
                    row_issues.append({
                        "severity": "warning",
                        "code": "decision_label_mismatch",
                        "detail": f"declared={decision},expected={expected_decision}",
                    })

            parsed[qid] = {
                "qid": qid,
                "reviewer": reviewer,
                "decision": decision,
                "labels": labels,
                "notes": str(source.get(notes_field) or "").strip(),
                "line_number": line_number,
                "issues": row_issues,
                "valid_labels": not any(issue["severity"] == "error" for issue in row_issues),
            }
            for issue in row_issues:
                issues.append({
                    "qid": qid,
                    "line_number": line_number,
                    "reviewer_suffix": reviewer_suffix,
                    **issue,
                })

    expected_qids = set(evidence) if required_qids is None else set(required_qids)
    for qid in sorted(set(parsed) - expected_qids):
        issues.append({
            "qid": qid,
            "line_number": parsed[qid]["line_number"],
            "reviewer_suffix": reviewer_suffix,
            "severity": "error",
            "code": "unexpected_qid",
        })
        parsed[qid]["valid_labels"] = False
    for qid in sorted(expected_qids - set(parsed)):
        issues.append({
            "qid": qid,
            "line_number": None,
            "reviewer_suffix": reviewer_suffix,
            "severity": "error",
            "code": "missing_qid",
        })
    return parsed, issues


def compare_reviews(
    evidence: Dict[str, Dict[str, Any]],
    review_a: Dict[str, Dict[str, Any]],
    review_b: Dict[str, Dict[str, Any]],
) -> tuple[Dict[str, Any], list[Dict[str, Any]], list[Dict[str, Any]]]:
    exact = 0
    valid_pairs = 0
    set_exact = 0
    intersections = 0
    unions = 0
    shared_grade_agree = 0
    shared_grade_total = 0
    disagreements: list[Dict[str, Any]] = []
    consensus: list[Dict[str, Any]] = []

    for qid in sorted(evidence):
        a = review_a.get(qid)
        b = review_b.get(qid)
        current = _normalized_current_labels(evidence[qid])
        pair_valid = bool(a and b and a["valid_labels"] and b["valid_labels"])
        if pair_valid:
            valid_pairs += 1
            a_labels = a["labels"]
            b_labels = b["labels"]
            a_ids = set(a_labels)
            b_ids = set(b_labels)
            intersections += len(a_ids & b_ids)
            unions += len(a_ids | b_ids)
            set_exact += int(a_ids == b_ids)
            for chunk_id in a_ids & b_ids:
                shared_grade_total += 1
                shared_grade_agree += int(a_labels[chunk_id] == b_labels[chunk_id])
            if a_labels == b_labels:
                exact += 1
                consensus.append({
                    "qid": qid,
                    "final_relevant_chunks": a_labels,
                    "reviewer_a": a["reviewer"],
                    "reviewer_b": b["reviewer"],
                })
                continue

        disagreements.append({
            "qid": qid,
            "query": evidence[qid].get("query") or "",
            "flags": "|".join(evidence[qid].get("flags") or []),
            "current_labels_json": json.dumps(current, ensure_ascii=False, sort_keys=True),
            "labels_a_json": json.dumps((a or {}).get("labels") or {}, ensure_ascii=False, sort_keys=True),
            "labels_b_json": json.dumps((b or {}).get("labels") or {}, ensure_ascii=False, sort_keys=True),
            "notes_a": (a or {}).get("notes") or "",
            "notes_b": (b or {}).get("notes") or "",
            "valid_a": bool(a and a["valid_labels"]),
            "valid_b": bool(b and b["valid_labels"]),
        })

    query_count = len(evidence)
    metrics = {
        "query_count": query_count,
        "valid_pair_count": valid_pairs,
        "exact_label_agreement_count": exact,
        "exact_label_agreement_rate": exact / query_count if query_count else 0.0,
        "set_agreement_count": set_exact,
        "set_agreement_rate": set_exact / query_count if query_count else 0.0,
        "micro_chunk_jaccard": intersections / unions if unions else 0.0,
        "shared_chunk_grade_agreement": (
            shared_grade_agree / shared_grade_total if shared_grade_total else 0.0
        ),
        "consensus_count": len(consensus),
        "adjudication_required_count": len(disagreements),
    }
    return metrics, disagreements, consensus


def _write_csv(path: Path, rows: list[Dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _error_qids(issues: list[Dict[str, Any]], reviewer_suffix: str) -> list[str]:
    return sorted({
        str(issue["qid"])
        for issue in issues
        if issue.get("reviewer_suffix") == reviewer_suffix
        and issue.get("severity") == "error"
        and issue.get("qid")
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", default="results/review/v2_20/review_evidence.jsonl")
    parser.add_argument("--review-a", required=True)
    parser.add_argument("--review-b", required=True)
    parser.add_argument("--review-b-retry")
    parser.add_argument("--output-dir", default="results/review/v2_20/validated")
    args = parser.parse_args()

    def rooted(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    evidence = load_evidence(rooted(args.evidence))
    review_a, issues_a = load_review(rooted(args.review_a), evidence, reviewer_suffix="a")
    review_b, issues_b = load_review(rooted(args.review_b), evidence, reviewer_suffix="b")
    original_invalid_b_qids = set(_error_qids(issues_b, "b"))
    if args.review_b_retry:
        retry_b, retry_issues = load_review(
            rooted(args.review_b_retry),
            evidence,
            reviewer_suffix="b",
            required_qids=original_invalid_b_qids,
        )
        issues_b = [
            issue for issue in issues_b
            if str(issue.get("qid") or "") not in original_invalid_b_qids
        ] + retry_issues
        for qid in original_invalid_b_qids:
            if qid in retry_b:
                review_b[qid] = retry_b[qid]
    metrics, disagreements, consensus = compare_reviews(evidence, review_a, review_b)
    output_dir = rooted(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    issue_counts: Dict[str, int] = {}
    for issue in issues_a + issues_b:
        key = f"{issue['severity']}:{issue['code']}"
        issue_counts[key] = issue_counts.get(key, 0) + 1
    invalid_a_qids = _error_qids(issues_a, "a")
    invalid_b_qids = _error_qids(issues_b, "b")
    report = {
        "schema_version": 1,
        **metrics,
        "review_a_row_count": len(review_a),
        "review_b_row_count": len(review_b),
        "review_b_retry_applied": bool(args.review_b_retry),
        "issue_counts": dict(sorted(issue_counts.items())),
        "retry_required": {
            "reviewer_a": len(invalid_a_qids),
            "reviewer_b": len(invalid_b_qids),
        },
        "issues": issues_a + issues_b,
        "qrel_mutated": False,
    }
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        output_dir / "adjudication_required.csv",
        disagreements,
        [
            "qid", "query", "flags", "current_labels_json", "labels_a_json",
            "labels_b_json", "notes_a", "notes_b", "valid_a", "valid_b",
        ],
    )
    _write_csv(
        output_dir / "exact_consensus.csv",
        [{
            "qid": row["qid"],
            "final_relevant_chunks_json": json.dumps(
                row["final_relevant_chunks"], ensure_ascii=False, sort_keys=True
            ),
            "reviewer_a": row["reviewer_a"],
            "reviewer_b": row["reviewer_b"],
        } for row in consensus],
        ["qid", "final_relevant_chunks_json", "reviewer_a", "reviewer_b"],
    )
    merged_b_rows = []
    for qid in sorted(evidence):
        row = review_b[qid]
        current = _normalized_current_labels(evidence[qid])
        merged_b_rows.append({
            "qid": qid,
            "reviewer_b": row["reviewer"],
            "decision_b": "accept" if row["labels"] == current else "change",
            "labels_b_json": json.dumps(row["labels"], ensure_ascii=False, sort_keys=True),
            "notes_b": row["notes"],
        })
    _write_csv(
        output_dir / "reviewer_b_merged_normalized.csv",
        merged_b_rows,
        ["qid", "reviewer_b", "decision_b", "labels_b_json", "notes_b"],
    )

    disagreement_qids = [row["qid"] for row in disagreements]
    adjudication_evidence_path = output_dir / "adjudication_evidence.jsonl"
    adjudication_evidence_path.write_text(
        "".join(
            json.dumps({
                "qid": qid,
                "query": evidence[qid].get("query") or "",
                "query_type": evidence[qid].get("query_type") or "",
                "reference_answer": evidence[qid].get("reference_answer") or "",
                "flags": evidence[qid].get("flags") or [],
                "current_labels": evidence[qid].get("current_labels") or [],
                "reviewer_a": {
                    "labels": review_a[qid]["labels"],
                    "notes": review_a[qid]["notes"],
                },
                "reviewer_b": {
                    "labels": review_b[qid]["labels"],
                    "notes": review_b[qid]["notes"],
                },
            }, ensure_ascii=False, sort_keys=True) + "\n"
            for qid in disagreement_qids
        ),
        encoding="utf-8",
    )
    _write_csv(
        output_dir / "adjudication_template.csv",
        [{
            "qid": qid,
            "adjudicator": "",
            "adjudication": "",
            "final_relevant_chunks_json": "",
            "notes": "",
        } for qid in disagreement_qids],
        ["qid", "adjudicator", "adjudication", "final_relevant_chunks_json", "notes"],
    )
    retry_evidence_path = output_dir / "reviewer_b_retry_evidence.jsonl"
    retry_evidence_path.write_text(
        "".join(
            json.dumps(evidence[qid], ensure_ascii=False, sort_keys=True) + "\n"
            for qid in invalid_b_qids
        ),
        encoding="utf-8",
    )
    _write_csv(
        output_dir / "reviewer_b_retry_template.csv",
        [{
            "qid": qid,
            "reviewer_b": "chatgpt_web_b_retry",
            "decision_b": "",
            "labels_b_json": "",
            "notes_b": "",
        } for qid in invalid_b_qids],
        ["qid", "reviewer_b", "decision_b", "labels_b_json", "notes_b"],
    )
    print(json.dumps(report | {
        "report": str(output_dir / "validation_report.json"),
        "adjudication": str(output_dir / "adjudication_required.csv"),
        "consensus": str(output_dir / "exact_consensus.csv"),
        "reviewer_b_retry_evidence": str(retry_evidence_path),
        "reviewer_b_retry_template": str(output_dir / "reviewer_b_retry_template.csv"),
        "reviewer_b_merged": str(output_dir / "reviewer_b_merged_normalized.csv"),
        "adjudication_evidence": str(adjudication_evidence_path),
        "adjudication_template": str(output_dir / "adjudication_template.csv"),
    }, ensure_ascii=False, sort_keys=True))
    return 0 if not any(issue["severity"] == "error" for issue in issues_a + issues_b) else 2


if __name__ == "__main__":
    raise SystemExit(main())
