#!/usr/bin/env python3
"""Merge reviewed v2.20 labels and freeze the final Qrel artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent.parent
ADJUDICATION_FIELDS = [
    "qid", "adjudicator", "adjudication", "final_relevant_chunks_json", "notes",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], bytes]:
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    qids = [str(row.get("qid") or "").strip() for row in rows]
    if not rows or any(not qid for qid in qids) or len(qids) != len(set(qids)):
        raise ValueError(f"{path} must contain unique non-empty qids")
    return rows, data


def load_csv(path: Path, required_fields: Iterable[str]) -> tuple[list[dict[str, str]], bytes]:
    data = path.read_bytes()
    with io.StringIO(data.decode("utf-8-sig"), newline="") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(set(required_fields) - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path} missing fields: {missing}")
        rows = [dict(row) for row in reader]
    qids = [str(row.get("qid") or "").strip() for row in rows]
    if any(not qid for qid in qids) or len(qids) != len(set(qids)):
        raise ValueError(f"{path} must contain unique non-empty qids")
    return rows, data


def parse_labels(raw: str, *, qid: str, allowed: set[str]) -> dict[str, int]:
    try:
        source = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{qid}: invalid labels JSON: {exc}") from exc
    if not isinstance(source, dict) or not source:
        raise ValueError(f"{qid}: final labels must be a non-empty JSON object")
    labels: dict[str, int] = {}
    for chunk_id, grade in source.items():
        if isinstance(grade, bool):
            raise ValueError(f"{qid}: invalid grade for {chunk_id}: {grade}")
        try:
            value = float(grade)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{qid}: invalid grade for {chunk_id}: {grade}") from exc
        if value not in {1.0, 2.0}:
            raise ValueError(f"{qid}: invalid grade for {chunk_id}: {grade}")
        chunk_id = str(chunk_id)
        if chunk_id not in allowed:
            raise ValueError(f"{qid}: chunk outside reviewed evidence: {chunk_id}")
        labels[chunk_id] = int(value)
    return dict(sorted(labels.items()))


def _row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in rows}


def _allowed_labels(source_rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    return {
        str(row["qid"]): {str(chunk_id) for chunk_id in (row.get("relevant_chunks") or {})}
        for row in source_rows
    }


def merge_decisions(
    source_rows: list[dict[str, Any]],
    consensus_rows: list[dict[str, str]],
    adjudication_rows: list[dict[str, str]],
    retry_rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]], dict[str, int]]:
    source_qids = {str(row["qid"]) for row in source_rows}
    allowed = _allowed_labels(source_rows)
    consensus: dict[str, dict[str, Any]] = {}
    for row in consensus_rows:
        qid = str(row["qid"]).strip()
        if qid not in source_qids:
            raise ValueError(f"consensus contains unknown qid: {qid}")
        if not str(row.get("reviewer_a") or "").strip() or not str(row.get("reviewer_b") or "").strip():
            raise ValueError(f"{qid}: consensus requires both reviewers")
        consensus[qid] = {
            "labels": parse_labels(
                str(row.get("final_relevant_chunks_json") or ""), qid=qid, allowed=allowed[qid]
            ),
            "reviewer_a": str(row["reviewer_a"]).strip(),
            "reviewer_b": str(row["reviewer_b"]).strip(),
            "source": "exact_consensus",
        }

    adjudication_by_qid: dict[str, dict[str, str]] = {}
    unresolved: set[str] = set()
    for row in adjudication_rows:
        qid = str(row["qid"]).strip()
        if qid not in source_qids:
            raise ValueError(f"adjudication contains unknown qid: {qid}")
        status = str(row.get("adjudication") or "").strip().lower()
        if status not in {"resolved", "needs_full_text"}:
            raise ValueError(f"{qid}: invalid adjudication status: {status}")
        if not str(row.get("adjudicator") or "").strip():
            raise ValueError(f"{qid}: missing adjudicator")
        parse_labels(
            str(row.get("final_relevant_chunks_json") or ""), qid=qid, allowed=allowed[qid]
        )
        adjudication_by_qid[qid] = dict(row)
        if status == "needs_full_text":
            unresolved.add(qid)

    retry_by_qid = {str(row["qid"]).strip(): dict(row) for row in retry_rows}
    if set(retry_by_qid) != unresolved:
        raise ValueError(
            "retry qids must exactly match needs_full_text qids: "
            f"expected={sorted(unresolved)}, actual={sorted(retry_by_qid)}"
        )
    for qid, row in retry_by_qid.items():
        if str(row.get("adjudication") or "").strip().lower() != "resolved":
            raise ValueError(f"{qid}: full-text retry must be resolved")
        if not str(row.get("adjudicator") or "").strip():
            raise ValueError(f"{qid}: full-text retry missing adjudicator")
        parse_labels(
            str(row.get("final_relevant_chunks_json") or ""), qid=qid, allowed=allowed[qid]
        )
        adjudication_by_qid[qid] = row

    if set(consensus) & set(adjudication_by_qid):
        raise ValueError("consensus and adjudication qids overlap")
    covered = set(consensus) | set(adjudication_by_qid)
    if covered != source_qids:
        raise ValueError(
            "final decisions must cover every query exactly once: "
            f"missing={sorted(source_qids - covered)}, extra={sorted(covered - source_qids)}"
        )

    decisions = dict(consensus)
    normalized_adjudication: list[dict[str, str]] = []
    for qid in sorted(adjudication_by_qid):
        row = adjudication_by_qid[qid]
        labels = parse_labels(
            str(row.get("final_relevant_chunks_json") or ""), qid=qid, allowed=allowed[qid]
        )
        decisions[qid] = {
            "labels": labels,
            "adjudicator": str(row["adjudicator"]).strip(),
            "notes": str(row.get("notes") or "").strip(),
            "source": "adjudication",
        }
        normalized_adjudication.append({
            "qid": qid,
            "adjudicator": str(row["adjudicator"]).strip(),
            "adjudication": "resolved",
            "final_relevant_chunks_json": json.dumps(labels, ensure_ascii=False, sort_keys=True),
            "notes": str(row.get("notes") or "").strip(),
        })
    counts = {
        "query_count": len(source_qids),
        "exact_consensus": len(consensus),
        "adjudicated": len(adjudication_by_qid),
        "full_text_retries": len(retry_by_qid),
    }
    return decisions, normalized_adjudication, counts


def build_final_rows(
    working_rows: list[dict[str, Any]], decisions: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for source in working_rows:
        row = json.loads(json.dumps(source, ensure_ascii=False))
        qid = str(row["qid"])
        decision = decisions[qid]
        row["relevant_chunks"] = decision["labels"]
        row["reviewed"] = True
        metadata = dict(row.get("metadata") or {})
        metadata["benchmark_version"] = "v2.20"
        metadata["review_status"] = "frozen"
        metadata["qrel_review_method"] = "independent_double_review_with_adjudication"
        metadata["human_decision"] = "resolved"
        metadata["human_label_agreement"] = decision["source"]
        if decision["source"] == "exact_consensus":
            metadata["reviewer_a"] = decision["reviewer_a"]
            metadata["reviewer_b"] = decision["reviewer_b"]
            metadata.pop("adjudicator", None)
            metadata.pop("human_notes", None)
        else:
            metadata["adjudicator"] = decision["adjudicator"]
            metadata["human_notes"] = decision["notes"]
            metadata.pop("reviewer_a", None)
            metadata.pop("reviewer_b", None)
        row["metadata"] = metadata
        output.append(row)
    return output


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def qrel_bytes(rows: list[dict[str, Any]]) -> bytes:
    payload = {
        "schema_version": 1,
        "benchmark_version": "v2.20",
        "query_count": len(rows),
        "qrels": {
            str(row["qid"]): dict(sorted((row.get("relevant_chunks") or {}).items()))
            for row in rows
        },
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def adjudication_bytes(rows: list[dict[str, str]]) -> bytes:
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=ADJUDICATION_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode("utf-8")


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default="data/golden_queries/v2_20/queries.jsonl")
    parser.add_argument("--source-queries", default="data/golden_queries/v2_20/source_queries_v2_19.jsonl")
    parser.add_argument("--manifest", default="data/golden_queries/v2_20/manifest.json")
    parser.add_argument("--consensus", default="results/review/v2_20/validated_retry/exact_consensus.csv")
    parser.add_argument("--adjudication", required=True)
    parser.add_argument(
        "--retry", default="results/review/v2_20/final_adjudication/full_text_retry_template.csv"
    )
    parser.add_argument("--final-qrel", default="data/golden_queries/v2_20/final_qrel.json")
    parser.add_argument(
        "--normalized-adjudication",
        default="results/review/v2_20/final_adjudication/adjudication_resolved_109.csv",
    )
    parser.add_argument(
        "--freeze-report", default="results/review/v2_20/final_adjudication/freeze_report.json"
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    paths = {name: resolve(getattr(args, name)) for name in (
        "queries", "source_queries", "manifest", "consensus", "adjudication", "retry",
        "final_qrel", "normalized_adjudication", "freeze_report",
    )}
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    source_rows, source_data = load_jsonl(paths["source_queries"])
    working_rows, working_data = load_jsonl(paths["queries"])
    if [row["qid"] for row in source_rows] != [row["qid"] for row in working_rows]:
        raise ValueError("source and working query order/qids differ")
    if len(source_rows) != int(manifest.get("query_count") or 0):
        raise ValueError("manifest query_count does not match source queries")
    if sha256(source_data) != manifest.get("frozen_copy_sha256"):
        raise ValueError("frozen source queries hash mismatch")

    consensus_rows, consensus_data = load_csv(
        paths["consensus"], {"qid", "final_relevant_chunks_json", "reviewer_a", "reviewer_b"}
    )
    adjudication_rows, adjudication_data = load_csv(paths["adjudication"], ADJUDICATION_FIELDS)
    retry_rows, retry_data = load_csv(paths["retry"], ADJUDICATION_FIELDS)
    decisions, normalized_rows, counts = merge_decisions(
        source_rows, consensus_rows, adjudication_rows, retry_rows
    )
    final_rows = build_final_rows(working_rows, decisions)
    final_queries_data = jsonl_bytes(final_rows)
    final_qrel_data = qrel_bytes(final_rows)
    normalized_data = adjudication_bytes(normalized_rows)

    current_hash = sha256(working_data)
    allowed_current_hashes = {
        str(manifest.get("working_queries_sha256") or ""),
        sha256(final_queries_data),
        str(manifest.get("final_queries_sha256") or ""),
    } - {""}
    if current_hash not in allowed_current_hashes:
        raise ValueError("working queries changed outside the reviewed freeze workflow")

    frozen_at = str(manifest.get("frozen_at") or datetime.now(timezone.utc).isoformat())
    final_manifest = dict(manifest)
    final_manifest.update({
        "schema_version": 2,
        "review_status": "frozen",
        "frozen_at": frozen_at,
        "review_counts": counts,
        "consensus_sha256": sha256(consensus_data),
        "adjudication_source_sha256": sha256(adjudication_data),
        "adjudication_retry_sha256": sha256(retry_data),
        "normalized_adjudication_sha256": sha256(normalized_data),
        "final_queries_sha256": sha256(final_queries_data),
        "final_qrel_sha256": sha256(final_qrel_data),
        "final_qrel_file": paths["final_qrel"].name,
    })
    manifest_data = (
        json.dumps(final_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    report = {
        "schema_version": 1,
        "ready_to_freeze": True,
        "applied": bool(args.apply),
        "review_status": "frozen" if args.apply else "validated",
        "counts": counts,
        "hashes": {
            "final_queries_sha256": sha256(final_queries_data),
            "final_qrel_sha256": sha256(final_qrel_data),
            "normalized_adjudication_sha256": sha256(normalized_data),
        },
    }
    report_data = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")

    if args.apply:
        atomic_write(paths["normalized_adjudication"], normalized_data)
        atomic_write(paths["final_qrel"], final_qrel_data)
        atomic_write(paths["queries"], final_queries_data)
        atomic_write(paths["freeze_report"], report_data)
        atomic_write(paths["manifest"], manifest_data)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
