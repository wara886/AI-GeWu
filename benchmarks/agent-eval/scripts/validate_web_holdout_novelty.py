#!/usr/bin/env python3
"""Reject lexical overlap between a new Web holdout and prior development cases."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if "final" in {part.casefold() for part in path.parts} or "_final" in path.name.casefold():
        raise ValueError(f"sealed final data cannot be used for novelty checks: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(char for char in text if char.isalnum())


def lexical_tokens(value: Any) -> set[str]:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    tokens = set(re.findall(r"[a-z][a-z0-9.+#-]{1,}|\d+(?:\.\d+)?", text))
    for run in re.findall(r"[\u3400-\u9fff]{2,}", text):
        tokens.update(run[index:index + 2] for index in range(len(run) - 1))
    return tokens


def _atomic_text(case: dict[str, Any]) -> str:
    return " ".join(str(item.get("question") or "") for item in case.get("atomic_questions") or [])


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def validate_novelty(
    candidate_path: Path,
    reference_paths: list[Path],
    *,
    threshold: float = 0.55,
) -> dict[str, Any]:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    candidates = _load_jsonl(candidate_path)
    references = [row for path in reference_paths for row in _load_jsonl(path)]
    errors: list[str] = []
    candidate_ids = [str(row.get("case_id") or "") for row in candidates]
    reference_ids = [str(row.get("case_id") or "") for row in references]
    if len(candidate_ids) != len(set(candidate_ids)):
        errors.append("candidate case_id values must be unique")
    if set(candidate_ids) & set(reference_ids):
        errors.append("candidate case_id values overlap the reference set")

    exact_matches: list[dict[str, str]] = []
    near_matches: list[dict[str, Any]] = []
    top_pairs: list[dict[str, Any]] = []
    reference_features = [
        (
            row,
            normalize_text(row.get("query")),
            normalize_text(_atomic_text(row)),
            lexical_tokens(row.get("query")),
            lexical_tokens(_atomic_text(row)),
        )
        for row in references
    ]
    for candidate in candidates:
        candidate_id = str(candidate.get("case_id") or "")
        query_norm = normalize_text(candidate.get("query"))
        atomic_norm = normalize_text(_atomic_text(candidate))
        query_tokens = lexical_tokens(candidate.get("query"))
        atomic_tokens = lexical_tokens(_atomic_text(candidate))
        best: dict[str, Any] | None = None
        for reference, ref_query_norm, ref_atomic_norm, ref_query_tokens, ref_atomic_tokens in reference_features:
            reference_id = str(reference.get("case_id") or "")
            if query_norm and query_norm == ref_query_norm:
                exact_matches.append({
                    "candidate_case_id": candidate_id,
                    "reference_case_id": reference_id,
                    "field": "query",
                })
            if atomic_norm and atomic_norm == ref_atomic_norm:
                exact_matches.append({
                    "candidate_case_id": candidate_id,
                    "reference_case_id": reference_id,
                    "field": "atomic_questions",
                })
            query_score = _jaccard(query_tokens, ref_query_tokens)
            atomic_score = _jaccard(atomic_tokens, ref_atomic_tokens)
            query_to_atomic_score = _jaccard(query_tokens, ref_atomic_tokens)
            atomic_to_query_score = _jaccard(atomic_tokens, ref_query_tokens)
            score = max(
                query_score,
                atomic_score,
                query_to_atomic_score,
                atomic_to_query_score,
            )
            pair = {
                "candidate_case_id": candidate_id,
                "reference_case_id": reference_id,
                "score": round(score, 6),
                "query_score": round(query_score, 6),
                "atomic_score": round(atomic_score, 6),
                "query_to_atomic_score": round(query_to_atomic_score, 6),
                "atomic_to_query_score": round(atomic_to_query_score, 6),
            }
            if best is None or score > float(best["score"]):
                best = pair
        if best:
            top_pairs.append(best)
            if float(best["score"]) >= threshold:
                near_matches.append(best)
    if exact_matches:
        errors.append(f"found {len(exact_matches)} exact query/atomic overlaps")
    if near_matches:
        errors.append(f"found {len(near_matches)} near-duplicate candidates at threshold {threshold}")
    top_pairs.sort(key=lambda item: (-float(item["score"]), item["candidate_case_id"]))
    return {
        "status": "ok" if not errors else "error",
        "candidate_count": len(candidates),
        "reference_count": len(references),
        "threshold": threshold,
        "exact_match_count": len(exact_matches),
        "near_match_count": len(near_matches),
        "maximum_similarity": top_pairs[0]["score"] if top_pairs else 0.0,
        "exact_matches": exact_matches,
        "near_matches": near_matches,
        "top_pairs": top_pairs[:20],
        "candidate_sha256": _sha256(candidate_path),
        "reference_files": [
            {"path": str(path), "sha256": _sha256(path)} for path in reference_paths
        ],
        "final_split_executed": False,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = validate_novelty(args.candidates, args.reference, threshold=args.threshold)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
