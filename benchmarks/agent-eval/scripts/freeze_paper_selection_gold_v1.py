#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SEED = "paper-selection-s3-gold-v1-20260723"
QUOTAS = {"tune": 40, "validation": 30, "final": 30}


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_splits(rows: list[dict[str, Any]]) -> dict[str, str]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["track"]].append(row)
    assignments: dict[str, str] = {}
    for track in ("non-imaging-optics", "ai-agent"):
        if len(grouped[track]) != 100:
            raise ValueError(f"{track} requires 100 adjudicated candidates, got {len(grouped[track])}")
        ordered = sorted(
            grouped[track],
            key=lambda row: hashlib.sha256(f"{SEED}:{row['paper_id']}".encode()).hexdigest(),
        )
        cursor = 0
        for split in ("tune", "validation", "final"):
            for row in ordered[cursor:cursor + QUOTAS[split]]:
                assignments[row["paper_id"]] = split
            cursor += QUOTAS[split]
    return assignments


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze Paper Selection Gold v1 with balanced per-track splits.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    rows = _load(args.dataset)
    assignments = assign_splits(rows)
    outputs = {
        "tune": args.output_dir / "paper_selection_s3_gold_v1_tune_80.jsonl",
        "validation": args.output_dir / "paper_selection_s3_gold_v1_validation_60.jsonl",
        "final": args.output_dir / "paper_selection_s3_gold_v1_final_60.jsonl",
    }
    rows_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        frozen = copy.deepcopy(row)
        frozen["split"] = assignments[row["paper_id"]]
        frozen["review_status"] = "frozen"
        rows_by_split[frozen["split"]].append(frozen)
    for split, path in outputs.items():
        with path.open("w", encoding="utf-8") as handle:
            for row in sorted(rows_by_split[split], key=lambda item: item["paper_id"]):
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "status": "frozen_paper_selection_gold_v1",
        "seed": SEED,
        "source_dataset_sha256": _sha(args.dataset),
        "paper_count": len(rows),
        "split_counts": {split: len(rows_by_split[split]) for split in outputs},
        "track_counts": dict(sorted(Counter(row["track"] for row in rows).items())),
        "split_track_counts": {
            split: dict(sorted(Counter(row["track"] for row in split_rows).items()))
            for split, split_rows in rows_by_split.items()
        },
        "split_label_counts": {
            split: dict(sorted(Counter(row["gold"]["label"] for row in split_rows).items()))
            for split, split_rows in rows_by_split.items()
        },
        "files": {split: {"path": str(path), "sha256": _sha(path)} for split, path in outputs.items()},
        "final_evaluated": False,
        "product_ranker_used_for_freeze": False,
        "same_family_reviewer_limitation": True,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
