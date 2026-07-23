#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


DETERMINISTIC_RESOLUTIONS = {
    "intent-s3a-011": "custom",
    "intent-s3a-012": "B",
    "intent-s3a-034": "B",
    "intent-s3a-035": "B",
    "intent-s3a-059": "B",
    "intent-s3a-060": "B",
    "intent-s3a-070": "B",
    "intent-s3a-082": "B",
    "intent-s3a-083": "B",
    "intent-s3a-095": "B",
    "intent-s3a-106": "B",
    "intent-s3a-111": "B",
    "intent-s3a-113": "A",
    "intent-s3a-114": "B",
    "intent-s3a-117": "B",
    "intent-s3a-120": "B",
}

SEMANTIC_REVIEW_IDS = {
    "intent-s3a-024",
    "intent-s3a-051",
    "intent-s3a-058",
    "intent-s3a-079",
    "intent-s3a-088",
    "intent-s3a-090",
    "intent-s3a-115",
}

CUSTOM_LABELS = {
    "intent-s3a-011": {
        "expected_count": 3,
        "expected_routes": ["rag", "web", "chat"],
        "expected_dependencies": [["i1", "i3"], ["i2", "i3"]],
        "expected_constraints": [],
        "expected_intent_constraints": {"i2": ["authoritative_source"]},
        "expected_confirmation_ids": [],
        "expected_clarification": False,
    }
}

RATIONALES = {
    "intent-s3a-011": (
        "NIST is an explicitly named authoritative source for the web comparison only; "
        "the constraint is node-scoped to i2 rather than global."
    ),
    "intent-s3a-012": "The no-download instruction applies only to the literature Skill node i1.",
    "intent-s3a-034": "The no-download instruction applies only to the paper recommendation Skill node i1.",
    "intent-s3a-035": (
        "Vendor-only sourcing and explicit uncertainty apply only to the web verification node i2."
    ),
    "intent-s3a-059": "Official-site sourcing applies only to the web incident-notice node i2.",
    "intent-s3a-060": (
        "Web, RAG and tool routes do not by themselves imply cite_sources, authoritative_source "
        "or knowledge_only constraints."
    ),
    "intent-s3a-070": (
        "Official-site verification is scoped to i2 and Word output is scoped to the report node i3."
    ),
    "intent-s3a-082": "Cloud-service official-site sourcing applies only to web node i2.",
    "intent-s3a-083": "Selecting the RAG route does not explicitly require knowledge-only answering.",
    "intent-s3a-095": "Official-site verification applies only to firmware lookup node i2.",
    "intent-s3a-106": "Official-site status verification applies only to web node i2.",
    "intent-s3a-111": (
        "Project-homepage verification is scoped to i3 and Markdown output is scoped to i4."
    ),
    "intent-s3a-113": "Selecting the RAG route does not explicitly require knowledge-only answering.",
    "intent-s3a-114": "The cloud-vendor maintenance announcement requirement applies only to web node i2.",
    "intent-s3a-117": "Table formatting applies only to the comparison-output node i4.",
    "intent-s3a-120": (
        "Author-homepage verification is scoped to i3 and Word output is scoped to i5."
    ),
}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _labels_from_review(disagreement: Dict[str, Any], lane: str) -> Dict[str, Any]:
    return disagreement[f"review_{lane.lower()}"]["reviewed_labels"]


def build_outputs(
    candidate_path: Path,
    disagreement_path: Path,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    candidates = {row["case_id"]: row for row in _read_jsonl(candidate_path)}
    disagreements = {row["case_id"]: row for row in _read_jsonl(disagreement_path)}
    expected_ids = set(DETERMINISTIC_RESOLUTIONS) | SEMANTIC_REVIEW_IDS
    if set(disagreements) != expected_ids:
        missing = sorted(expected_ids - set(disagreements))
        unexpected = sorted(set(disagreements) - expected_ids)
        raise ValueError(f"unexpected disagreement set; missing={missing}, unexpected={unexpected}")

    resolutions = []
    for case_id, source in DETERMINISTIC_RESOLUTIONS.items():
        disagreement = disagreements[case_id]
        labels = CUSTOM_LABELS[case_id] if source == "custom" else _labels_from_review(disagreement, source)
        resolutions.append(
            {
                "adjudication_schema_version": 1,
                "case_id": case_id,
                "status": "deterministic_resolved",
                "basis": "explicit_constraint_scope_rule",
                "selected_source": source,
                "rationale": RATIONALES[case_id],
                "resolved_labels": labels,
            }
        )

    third_review = []
    for case_id in sorted(SEMANTIC_REVIEW_IDS):
        candidate = candidates[case_id]
        disagreement = disagreements[case_id]
        third_review.append(
            {
                "case_id": case_id,
                "query": candidate["query"],
                "difficulty": candidate["difficulty"],
                "tags": candidate["tags"],
                "safety_note": candidate.get("safety_note"),
                "fields_requiring_review": disagreement["different_fields"],
                "review_reason": (
                    "Independent semantic judgment is required for task boundaries, dependencies, "
                    "conditional execution, or confirmation placement."
                ),
            }
        )

    report = {
        "schema_version": 1,
        "status": "needs_heterogeneous_review",
        "candidate_sha256": _sha256(candidate_path),
        "disagreements_sha256": _sha256(disagreement_path),
        "disagreement_count": len(disagreements),
        "deterministic_resolution_count": len(resolutions),
        "third_review_count": len(third_review),
        "deterministic_case_ids": [row["case_id"] for row in resolutions],
        "third_review_case_ids": [row["case_id"] for row in third_review],
        "gold_freeze_allowed": False,
        "blocking_reason": (
            "Reviewer A and Reviewer B are both GPT-5 family. A heterogeneous reviewer or explicit "
            "human adjudication is still required by the frozen S3 protocol."
        ),
    }
    return resolutions, third_review, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic adjudication and third-review packets")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--disagreements", type=Path, required=True)
    parser.add_argument("--resolved-output", type=Path, required=True)
    parser.add_argument("--third-review-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    args = parser.parse_args()
    resolutions, third_review, report = build_outputs(args.candidate, args.disagreements)
    _write_jsonl(args.resolved_output, resolutions)
    _write_jsonl(args.third_review_output, third_review)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
