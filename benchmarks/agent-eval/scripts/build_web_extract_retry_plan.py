#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_plan(
    snapshot_path: Path,
    review_a_path: Path,
    review_b_path: Path,
    adjudication_path: Path,
) -> list[dict[str, Any]]:
    snapshots = {row["snapshot_id"]: row for row in _load(snapshot_path)}
    review_a = {row["snapshot_id"]: row for row in _load(review_a_path)}
    review_b = {row["snapshot_id"]: row for row in _load(review_b_path)}
    retry_ids = [
        row["snapshot_id"] for row in _load(adjudication_path)
        if row["decision"] == "retry_targeted"
    ]
    plans = []
    for snapshot_id in retry_ids:
        snapshot = snapshots[snapshot_id]
        left = review_a[snapshot_id]
        right = review_b[snapshot_id]
        scored = []
        for source in snapshot["sources"]:
            url = source["url"]
            left_label = left["evidence_labels"].get(url, "irrelevant")
            right_label = right["evidence_labels"].get(url, "irrelevant")
            if left_label == right_label == "irrelevant":
                continue
            score = 0
            score += 100 if url in left["accepted_source_urls"] else 0
            score += 100 if url in right["accepted_source_urls"] else 0
            score += 30 if left_label in {"supports", "refutes"} else 0
            score += 30 if right_label in {"supports", "refutes"} else 0
            score += 10 if left_label == "context_only" else 0
            score += 10 if right_label == "context_only" else 0
            score += 5 if source["preferred_domain_match"] else 0
            score += max(0, 9 - int(source["rank"]))
            scored.append((score, source))
        if not scored:
            scored = [(0, source) for source in snapshot["sources"]]
        scored.sort(key=lambda item: (-item[0], item[1]["rank"], item[1]["url"]))
        selected = []
        selected_domains = set()
        if int(snapshot["required_min_sources"]) > 1:
            for _score, source in scored:
                domain = (urlparse(source["url"]).hostname or "").lower().removeprefix("www.")
                if domain in selected_domains:
                    continue
                selected.append(source["url"])
                selected_domains.add(domain)
                if len(selected) >= 4:
                    break
        for _score, source in scored:
            if source["url"] not in selected:
                selected.append(source["url"])
            if len(selected) >= 4:
                break
        query_text = str(snapshot["query"])
        advanced_markers = ("公式", "显存", "TDP", "互联", "更正", "撤稿", "formula", "specification")
        extract_depth = "advanced" if (
            any(urlparse(url).path.lower().endswith(".pdf") for url in selected)
            or any(marker.casefold() in query_text.casefold() for marker in advanced_markers)
        ) else "basic"
        plans.append({
            "snapshot_id": snapshot_id,
            "query": query_text,
            "urls": selected,
            "extract_depth": extract_depth,
            "max_chunks_per_source": 3,
            "uses_reference_answer": False,
        })
    return plans


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a deterministic Tavily Extract retry plan from dual review labels.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    plans = build_plan(args.snapshot, args.review_a, args.review_b, args.adjudication)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for plan in plans:
            handle.write(json.dumps(plan, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "status": "extract_retry_plan_not_executed",
        "snapshot_sha256": hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
        "review_a_sha256": hashlib.sha256(args.review_a.read_bytes()).hexdigest(),
        "review_b_sha256": hashlib.sha256(args.review_b.read_bytes()).hexdigest(),
        "adjudication_sha256": hashlib.sha256(args.adjudication.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "plan_count": len(plans),
        "url_count": sum(len(plan["urls"]) for plan in plans),
        "advanced_plan_count": sum(plan["extract_depth"] == "advanced" for plan in plans),
        "uses_reference_answer": False,
        "validation_or_final_created": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
