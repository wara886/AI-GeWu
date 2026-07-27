#!/usr/bin/env python3
"""Overlay targeted Web answer reviews onto a full review set deterministically."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _index(rows: list[dict[str, Any]], *, field: str, label: str) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        value = str(row.get(field) or "")
        if not value:
            raise ValueError(f"{label} contains a row without {field}")
        if value in result:
            raise ValueError(f"{label} contains duplicate {field}: {value}")
        result[value] = row
    return result


def merge_reviews(
    base_path: Path,
    replacement_paths: list[Path],
    candidates_path: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    candidates = _load_jsonl(candidates_path)
    if not candidates:
        raise ValueError("candidate file is empty")
    if any(str(item.get("split") or "") == "final" for item in candidates):
        raise ValueError("final split is sealed and cannot be merged")
    candidate_ids = [str(item.get("answer_id") or "") for item in candidates]
    if not all(candidate_ids) or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidate answer_id values must be non-empty and unique")

    base_rows = _load_jsonl(base_path)
    base_map = _index(base_rows, field="answer_id", label="base reviews")
    if set(base_map) != set(candidate_ids):
        raise ValueError("base review answer_id set must exactly match candidates")

    replacements = {}
    replacement_sources = {}
    for path in replacement_paths:
        rows = _load_jsonl(path)
        if not rows:
            raise ValueError(f"replacement review file is empty: {path}")
        for answer_id, row in _index(rows, field="answer_id", label=f"replacement {path}").items():
            if answer_id not in base_map:
                raise ValueError(f"replacement contains unknown answer_id: {answer_id}")
            if answer_id in replacements:
                raise ValueError(f"answer_id replaced more than once: {answer_id}")
            replacements[answer_id] = row
            replacement_sources[answer_id] = str(path)
    if not replacements:
        raise ValueError("at least one replacement review is required")

    merged = [replacements.get(str(row["answer_id"]), row) for row in base_rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in merged),
        encoding="utf-8",
    )
    report = {
        "status": "ok",
        "review_count": len(merged),
        "base_sha256": _sha256(base_path),
        "candidate_sha256": _sha256(candidates_path),
        "replacement_files": [
            {"path": str(path), "sha256": _sha256(path)} for path in replacement_paths
        ],
        "replaced_answer_ids": sorted(replacements),
        "replacement_sources": dict(sorted(replacement_sources.items())),
        "output_sha256": _sha256(output_path),
        "order_preserved": [str(row["answer_id"]) for row in merged]
        == [str(row["answer_id"]) for row in base_rows],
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
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = merge_reviews(
        args.base, args.replacement, args.candidates, args.output, args.report
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
