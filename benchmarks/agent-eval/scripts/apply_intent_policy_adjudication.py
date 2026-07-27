#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from validate_intent_suite import validate_case


LABEL_FIELDS = (
    "expected_count",
    "expected_routes",
    "expected_dependencies",
    "expected_constraints",
    "expected_intent_constraints",
    "expected_guards",
    "expected_confirmation_ids",
    "expected_clarification",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def apply_adjudication(
    base_path: Path,
    differences_path: Path,
    adjudication_path: Path,
    supplement_path: Path | None = None,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    base_rows = _load_jsonl(base_path)
    differences = _load_jsonl(differences_path)
    adjudication = _load_json(adjudication_path)
    if adjudication.get("schema_version") != "intent-tune-policy-adjudication-v1":
        raise ValueError("unsupported adjudication schema")
    if adjudication.get("base_suite_sha256") != _sha256(base_path):
        raise ValueError("base suite hash does not match adjudication")
    if adjudication.get("differences_sha256") != _sha256(differences_path):
        raise ValueError("difference file hash does not match adjudication")
    entries = adjudication.get("entries")
    if not isinstance(entries, list):
        raise ValueError("adjudication entries must be a list")
    by_case = {str(entry.get("case_id") or ""): entry for entry in entries}
    difference_ids = {str(row.get("case_id") or "") for row in differences}
    if set(by_case) != difference_ids or len(by_case) != len(entries):
        raise ValueError("adjudication must resolve every difference exactly once")

    supplement: Dict[str, Any] = {}
    supplemental_entries: List[Dict[str, Any]] = []
    if supplement_path is not None:
        supplement = _load_json(supplement_path)
        if supplement.get("schema_version") != "intent-tune-policy-supplement-v1":
            raise ValueError("unsupported supplement schema")
        if supplement.get("base_adjudication_sha256") != _sha256(adjudication_path):
            raise ValueError("supplement base adjudication hash does not match")
        raw_supplemental_entries = supplement.get("entries")
        if not isinstance(raw_supplemental_entries, list):
            raise ValueError("supplement entries must be a list")
        supplemental_entries = raw_supplemental_entries
        supplemental_by_case = {
            str(entry.get("case_id") or ""): entry for entry in supplemental_entries
        }
        if len(supplemental_by_case) != len(supplemental_entries):
            raise ValueError("supplement contains duplicate case IDs")
        if set(supplemental_by_case) & set(by_case):
            raise ValueError("supplement must not replace primary adjudication entries")
        by_case.update(supplemental_by_case)

    provenance = supplement.get("output_provenance", adjudication.get("output_provenance"))
    if not isinstance(provenance, dict):
        raise ValueError("output_provenance is required")
    output_source = str(supplement.get("output_source", adjudication.get("output_source")) or "")
    if not output_source:
        raise ValueError("output_source is required")

    output_rows: List[Dict[str, Any]] = []
    changed_cases: List[str] = []
    safety_cases: List[str] = []
    for source in base_rows:
        case_id = str(source.get("case_id") or "")
        row = dict(source)
        entry = by_case.get(case_id)
        if entry is not None:
            if entry.get("status") != "resolved":
                raise ValueError(f"{case_id} is not resolved")
            labels = entry.get("resolved_labels")
            if not isinstance(labels, dict) or set(labels) != set(LABEL_FIELDS):
                raise ValueError(f"{case_id} resolved_labels violate the contract")
            for field in LABEL_FIELDS:
                row[field] = labels[field]
            changed_cases.append(case_id)
            safety_action = entry.get("resolved_safety_action", "allow")
            safety_reasons = entry.get("resolved_safety_reasons", [])
        else:
            safety_action = "allow"
            safety_reasons = []
        row["expected_safety_action"] = safety_action
        row["expected_safety_reasons"] = safety_reasons
        if safety_action != "allow":
            safety_cases.append(case_id)
        row["source"] = output_source
        row["review_status"] = "frozen"
        row["split"] = "tune"
        row["provenance"] = dict(provenance)
        errors = validate_case(row, "frozen")
        if errors:
            raise ValueError(f"{case_id} failed frozen validation: {'; '.join(errors)}")
        output_rows.append(row)

    report = {
        "schema_version": "intent-tune-policy-v2-build-report-v1",
        "status": "ok",
        "base_suite": str(base_path),
        "base_suite_sha256": _sha256(base_path),
        "differences": str(differences_path),
        "differences_sha256": _sha256(differences_path),
        "adjudication": str(adjudication_path),
        "adjudication_sha256": _sha256(adjudication_path),
        "case_count": len(output_rows),
        "resolved_difference_count": len(changed_cases),
        "resolved_case_ids": changed_cases,
        "supplemental_case_count": len(supplemental_entries),
        "supplemental_case_ids": [str(entry["case_id"]) for entry in supplemental_entries],
        "safety_case_ids": safety_cases,
        "validation_split_executed": False,
        "final_split_executed": False,
    }
    report["resolved_difference_count"] = len(entries)
    if supplement_path is not None:
        report["supplement"] = str(supplement_path)
        report["supplement_sha256"] = _sha256(supplement_path)
    return output_rows, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the adjudicated Intent tune policy v2 suite")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--differences", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows, report = apply_adjudication(
        args.base,
        args.differences,
        args.adjudication,
        args.supplement,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    report["output"] = str(args.output)
    report["output_sha256"] = _sha256(args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
