#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["paper_id"]] = row
    return rows


def _label(topic: str, role: str) -> str:
    if "insufficient_evidence" in {topic, role}:
        return "insufficient_evidence"
    if topic in {"high", "medium"} and role in {"frontier", "formal", "both"}:
        return "eligible"
    return "ineligible"


def _exclusions(candidate: dict[str, Any], topic: str, role: str) -> list[str]:
    reasons: list[str] = []
    if topic == "out_of_scope":
        reasons.append("off_topic")
        if candidate["track"] == "ai-agent":
            reasons.append("not_agent_research")
    elif topic == "low":
        reasons.append("incidental_keyword")
    if "insufficient_evidence" in {topic, role}:
        reasons.append("insufficient_metadata")
        if not candidate["evidence"]["peer_review_checked"]:
            reasons.append("unverified_peer_review")
    elif role == "neither" and topic in {"high", "medium"}:
        published = date.fromisoformat(candidate["published"])
        if published < date(2024, 7, 23):
            reasons.append("stale_without_formal_value")
        else:
            reasons.append("other")
    return list(dict.fromkeys(reasons))


def adjudicate(candidate_path: Path, a_path: Path, b_path: Path, c_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = _load(candidate_path)
    reviewer_a = _load(a_path)
    reviewer_b = _load(b_path)
    reviewer_c = _load(c_path)
    if set(candidates) != set(reviewer_a) or set(candidates) != set(reviewer_b):
        raise ValueError("candidate and A/B review paper_id sets must match")
    expected_c = {
        paper_id for paper_id in candidates
        if reviewer_a[paper_id]["topic_relevance"] != reviewer_b[paper_id]["topic_relevance"]
        or reviewer_a[paper_id]["selection_role"] != reviewer_b[paper_id]["selection_role"]
    }
    if set(reviewer_c) != expected_c:
        raise ValueError(f"Reviewer C ids mismatch: expected {len(expected_c)}, got {len(reviewer_c)}")

    output: list[dict[str, Any]] = []
    resolution_counts = Counter()
    applied_patches = []
    for paper_id in sorted(candidates):
        candidate = copy.deepcopy(candidates[paper_id])
        left = reviewer_a[paper_id]
        right = reviewer_b[paper_id]
        if paper_id in expected_c:
            source = reviewer_c[paper_id]
            topic = source["topic_relevance"]
            role = source["selection_role"]
            resolution = "reviewer_c"
        else:
            topic = left["topic_relevance"]
            role = left["selection_role"]
            resolution = "a_b_core_agreement"
        resolution_counts[resolution] += 1

        if left["proposed_patch"] and left["proposed_patch"] == right["proposed_patch"]:
            for field, value in left["proposed_patch"].items():
                if field not in {"publication_type", "track", "venue"}:
                    raise ValueError(f"unsupported unanimous patch field {field} for {paper_id}")
                candidate[field] = value
            applied_patches.append({"paper_id": paper_id, "patch": left["proposed_patch"]})

        label = _label(topic, role)
        candidate["gold"] = {
            "label": label,
            "topic_relevance": topic,
            "selection_role": role,
            "exclusion_reasons": _exclusions(candidate, topic, role),
            "note": f"core_resolution={resolution}; unknown evidence was not converted to a negative fact",
        }
        candidate["split"] = "candidate"
        candidate["review_status"] = "adjudicated"
        output.append(candidate)
    report = {
        "status": "ok",
        "paper_count": len(output),
        "resolution_counts": dict(sorted(resolution_counts.items())),
        "label_counts": dict(sorted(Counter(row["gold"]["label"] for row in output).items())),
        "topic_relevance_counts": dict(sorted(Counter(row["gold"]["topic_relevance"] for row in output).items())),
        "selection_role_counts": dict(sorted(Counter(row["gold"]["selection_role"] for row in output).items())),
        "applied_unanimous_patches": applied_patches,
        "same_family_reviewer_limitation": True,
    }
    return output, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Adjudicate Paper Selection A/B reviews with core disagreements resolved by C.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--reviewer-a", type=Path, required=True)
    parser.add_argument("--reviewer-b", type=Path, required=True)
    parser.add_argument("--reviewer-c", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows, report = adjudicate(args.candidates, args.reviewer_a, args.reviewer_b, args.reviewer_c)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report["output_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
