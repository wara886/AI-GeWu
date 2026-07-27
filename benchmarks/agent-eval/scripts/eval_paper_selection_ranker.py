#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[3]
PRODUCT_RANKER = ROOT / "apps" / "python-agent" / "internal" / "skills" / "catalog" / "paper-daily-digest" / "scripts" / "fetch_papers.py"


def _load_product_ranker():
    spec = importlib.util.spec_from_file_location("paper_daily_fetch_for_eval", PRODUCT_RANKER)
    module = importlib.util.module_from_spec(spec)
    if not spec or not spec.loader:
        raise RuntimeError(f"cannot import product ranker from {PRODUCT_RANKER}")
    spec.loader.exec_module(module)
    return module


def _candidate(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": row["paper_id"],
        "title": row["title"],
        "abstract_original": row["abstract"],
        "published": row["published"],
        "venue": row["venue"],
        "publication_type": row["publication_type"],
        "citation_count": row["discovery"]["citation_count"],
        "provider": row["discovery"]["provider"],
        "pdf_url": row["urls"]["pdf"],
        "peer_reviewed": False,
        "retracted": False,
    }


def evaluate_track(
    rows: list[dict[str, Any]],
    track: str,
    as_of: date,
    score_fn: Callable[[str, dict[str, Any], date], tuple[float, list[str]]],
    prioritize_fn: Callable[[list[tuple[float, list[str], dict[str, Any]]], int], list[tuple[float, list[str], dict[str, Any]]]],
) -> dict[str, Any]:
    by_id = {row["paper_id"]: row for row in rows}
    ranked = []
    rejected = []
    for row in rows:
        candidate = _candidate(row)
        score, reasons = score_fn(track, candidate, as_of)
        if score >= 0:
            ranked.append((score, reasons, candidate))
        else:
            rejected.append(row["paper_id"])
    ranked.sort(key=lambda item: (item[0], item[2]["published"]), reverse=True)
    selected = prioritize_fn(ranked, 2)[:2]
    selected_rows = [by_id[item[2]["paper_id"]] for item in selected]
    eligible = sum(row["gold"]["label"] == "eligible" for row in selected_rows)
    relevant = sum(row["gold"]["topic_relevance"] in {"high", "medium"} for row in selected_rows)
    unresolved = sum(row["gold"]["label"] == "insufficient_evidence" for row in selected_rows)
    eligible_total = sum(row["gold"]["label"] == "eligible" for row in rows)
    frontier_hit = bool(selected_rows and selected_rows[0]["gold"]["selection_role"] in {"frontier", "both"})
    formal_hit = bool(len(selected_rows) > 1 and selected_rows[1]["gold"]["selection_role"] in {"formal", "both"})
    details = []
    for rank, (score, reasons, candidate) in enumerate(selected, 1):
        row = by_id[candidate["paper_id"]]
        details.append({
            "rank": rank,
            "paper_id": row["paper_id"],
            "title": row["title"],
            "score": round(float(score), 4),
            "score_reasons": reasons,
            "gold_label": row["gold"]["label"],
            "gold_topic_relevance": row["gold"]["topic_relevance"],
            "gold_selection_role": row["gold"]["selection_role"],
        })
    denominator = max(1, len(selected_rows))
    return {
        "candidate_count": len(rows),
        "rankable_count": len(ranked),
        "topical_rule_rejected_count": len(rejected),
        "gold_label_counts": dict(sorted(Counter(row["gold"]["label"] for row in rows).items())),
        "selected_count": len(selected_rows),
        "precision_at_2": eligible / denominator,
        "topic_precision_at_2": relevant / denominator,
        "eligible_recall_at_2": eligible / eligible_total if eligible_total else None,
        "insufficient_evidence_selected": unresolved,
        "frontier_slot_hit": frontier_hit,
        "formal_slot_hit": formal_hit,
        "selected": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the current paper ranker on the frozen validation candidate pool only.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(row.get("split") != "validation" for row in rows):
        raise ValueError("this baseline command only accepts a frozen validation split")
    module = _load_product_ranker()
    tracks = {}
    for track in ("non-imaging-optics", "ai-agent"):
        track_rows = [row for row in rows if row["track"] == track]
        tracks[track] = evaluate_track(
            track_rows, track, args.as_of, module.candidate_score, module.prioritize_ranked_candidates
        )
    selected_count = sum(item["selected_count"] for item in tracks.values())
    report = {
        "status": "ok",
        "scope": "validation_candidate_ranking_only",
        "dataset": str(args.dataset),
        "as_of": args.as_of.isoformat(),
        "product_ranker": str(PRODUCT_RANKER),
        "final_evaluated": False,
        "pdfs_downloaded": 0,
        "tracks": tracks,
        "macro_precision_at_2": sum(item["precision_at_2"] for item in tracks.values()) / len(tracks),
        "macro_topic_precision_at_2": sum(item["topic_precision_at_2"] for item in tracks.values()) / len(tracks),
        "insufficient_evidence_selected": sum(item["insufficient_evidence_selected"] for item in tracks.values()),
        "selected_count": selected_count,
        "limitations": [
            "This is not live discovery, PDF download, full-text analysis, or Word-report evaluation.",
            "Crossref-only frozen candidates contain incomplete OA, peer-review, and retraction evidence.",
            "The final split remains sealed and was not loaded by this command.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
