#!/usr/bin/env python3
"""Deterministically replace selected Web answer candidates without touching sealed final data."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


IDENTITY_FIELDS = ("answer_id", "case_id", "split", "query", "as_of", "atomic_questions")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _index(rows: list[dict[str, Any]], *, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        case_id = str(row.get("case_id") or "")
        if not case_id:
            raise ValueError(f"{label} contains a candidate without case_id")
        if case_id in result:
            raise ValueError(f"{label} contains duplicate case_id: {case_id}")
        result[case_id] = row
    return result


def _single_split(rows: list[dict[str, Any]], *, label: str) -> str:
    splits = {str(row.get("split") or "") for row in rows}
    if len(splits) != 1:
        raise ValueError(f"{label} must contain exactly one split, got {sorted(splits)}")
    split = next(iter(splits))
    if split == "final":
        raise ValueError("final split is sealed and cannot be merged")
    if split not in {"tune", "validation"}:
        raise ValueError(f"unsupported split in {label}: {split}")
    return split


def merge_candidates(
    base_path: Path,
    replacement_paths: list[Path],
    output_path: Path,
    report_path: Path,
    *,
    expected_split: str | None = None,
) -> dict[str, Any]:
    base_rows = _load_jsonl(base_path)
    if not base_rows:
        raise ValueError("base candidate file is empty")
    split = _single_split(base_rows, label="base")
    if expected_split and split != expected_split:
        raise ValueError(f"expected split {expected_split}, got {split}")
    base_map = _index(base_rows, label="base")

    replacements: dict[str, dict[str, Any]] = {}
    replacement_sources: dict[str, str] = {}
    for path in replacement_paths:
        rows = _load_jsonl(path)
        if not rows:
            raise ValueError(f"replacement file is empty: {path}")
        replacement_split = _single_split(rows, label=f"replacement {path}")
        if replacement_split != split:
            raise ValueError(
                f"replacement split mismatch for {path}: expected {split}, got {replacement_split}"
            )
        for case_id, row in _index(rows, label=f"replacement {path}").items():
            if case_id not in base_map:
                raise ValueError(f"replacement contains unknown case_id: {case_id}")
            if case_id in replacements:
                raise ValueError(f"case_id replaced more than once: {case_id}")
            base = base_map[case_id]
            mismatches = [field for field in IDENTITY_FIELDS if row.get(field) != base.get(field)]
            if mismatches:
                raise ValueError(
                    f"replacement identity mismatch for {case_id}: {', '.join(mismatches)}"
                )
            replacements[case_id] = row
            replacement_sources[case_id] = str(path)

    if not replacements:
        raise ValueError("at least one replacement candidate is required")

    merged = [copy.deepcopy(replacements.get(str(row["case_id"]), row)) for row in base_rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in merged),
        encoding="utf-8",
    )
    prompt_versions = Counter(str(row.get("prompt_version") or "") for row in merged)
    report = {
        "status": "composite_unreviewed",
        "split": split,
        "candidate_count": len(merged),
        "base_sha256": _sha256(base_path),
        "replacement_files": [
            {"path": str(path), "sha256": _sha256(path)} for path in replacement_paths
        ],
        "replaced_case_ids": sorted(replacements),
        "replacement_sources": dict(sorted(replacement_sources.items())),
        "prompt_version_counts": dict(sorted(prompt_versions.items())),
        "output_sha256": _sha256(output_path),
        "order_preserved": [str(row["case_id"]) for row in merged]
        == [str(row["case_id"]) for row in base_rows],
        "independent_review_complete": False,
        "freeze_allowed": False,
        "final_split_executed": False,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-split", choices=("tune", "validation"))
    args = parser.parse_args()
    report = merge_candidates(
        args.base,
        args.replacement,
        args.output,
        args.report,
        expected_split=args.expected_split,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
