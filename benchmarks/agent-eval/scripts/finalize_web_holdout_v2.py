#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REQUIRED_RETRIEVAL_METRICS = (
    "atomic_count_exact",
    "atomic_question_coverage",
    "query_to_atomic_mapping",
    "citation_to_question_mapping",
    "minimum_source_coverage",
    "cross_source_coverage",
    "dynamic_freshness_coverage",
    "generic_authority_coverage",
    "must_abstain_no_search",
    "source_to_question_mapping",
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: report must be a JSON object")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metric_pass(value: dict[str, Any]) -> bool:
    total = int(value.get("total") or 0)
    passed = int(value.get("passed") or 0)
    return passed == total


def finalize(
    manifest: dict[str, Any],
    retrieval: dict[str, Any],
    extract: dict[str, Any],
    answers: dict[str, Any],
    review_a: dict[str, Any],
    review_b: dict[str, Any],
    comparison: dict[str, Any],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    metrics = dict(retrieval.get("metrics") or {})
    for name in REQUIRED_RETRIEVAL_METRICS:
        value = dict(metrics.get(name) or {})
        if not _metric_pass(value):
            failures.append({"stage": "retrieval", "gate": name, "observed": value})
    if int(extract.get("claim_evidence_error_count") or 0):
        failures.append({
            "stage": "extract",
            "gate": "claim_evidence_error_count",
            "observed": int(extract.get("claim_evidence_error_count") or 0),
        })
    if int(answers.get("candidate_count") or 0) != int(manifest.get("case_count") or 0):
        failures.append({
            "stage": "answer",
            "gate": "candidate_coverage",
            "observed": int(answers.get("candidate_count") or 0),
        })
    for lane, report in (("review_a", review_a), ("review_b", review_b)):
        if report.get("status") != "ok":
            failures.append({
                "stage": "answer_review",
                "gate": f"{lane}_validator",
                "observed": {
                    "status": report.get("status"),
                    "error_count": len(report.get("errors") or []),
                },
            })
    if comparison.get("status") != "pass" or not comparison.get("freeze_allowed"):
        failures.append({
            "stage": "answer_review",
            "gate": "dual_review_consensus",
            "observed": {
                "status": comparison.get("status"),
                "dual_accept_count": comparison.get("dual_accept_count"),
                "disagreement_count": comparison.get("disagreement_count"),
            },
        })
    passed = not failures
    return {
        "status": "pass" if passed else "fail",
        "scope": "independent_web_holdout_v2_one_shot_product_validation",
        "case_count": manifest.get("case_count"),
        "atomic_question_count": manifest.get("atomic_question_count"),
        "failure_count": len(failures),
        "failures": failures,
        "retrieval_metrics": metrics,
        "retrieval_runtime": retrieval.get("runtime"),
        "extract_summary": {
            "status_counts": extract.get("extract_status_counts"),
            "provider_request_count": extract.get("provider_request_count"),
            "claim_evidence_record_count": extract.get("claim_evidence_record_count"),
            "claim_evidence_error_count": extract.get("claim_evidence_error_count"),
        },
        "answer_summary": {
            "model": answers.get("model"),
            "prompt_version": answers.get("prompt_version"),
            "candidate_count": answers.get("candidate_count"),
            "claim_guard_enabled": answers.get("claim_guard_enabled"),
            "excluded_source_count": answers.get("excluded_source_count"),
        },
        "review_summary": {
            "reviewer_a": {
                "status": review_a.get("status"),
                "decision_counts": review_a.get("decision_counts"),
                "atomic_support_counts": review_a.get("atomic_support_counts"),
                "error_count": len(review_a.get("errors") or []),
            },
            "reviewer_b": {
                "status": review_b.get("status"),
                "decision_counts": review_b.get("decision_counts"),
                "atomic_support_counts": review_b.get("atomic_support_counts"),
                "error_count": len(review_b.get("errors") or []),
            },
            "decision_agreement_rate": comparison.get("decision_agreement_rate"),
            "atomic_support_agreement_rate": comparison.get("atomic_support_agreement_rate"),
            "dual_accept_count": comparison.get("dual_accept_count"),
            "disagreement_count": comparison.get("disagreement_count"),
        },
        "web_shadow_allowed": passed,
        "holdout_rerun_allowed": False,
        "client_feature_flags_changed": False,
        "final_split_executed": False,
        "next_action": (
            "prepare_read_only_web_shadow" if passed else
            "move aggregated failure classes to a new tune suite; do not patch or rerun this holdout"
        ),
        "limitations": [
            "Generator and all reviewers are from the Codex/GPT model family.",
            "The Extract report's legacy validation_usage label says regression_only; this suite is an independent holdout by frozen protocol and hash.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Finalize the one-shot Web Holdout v2 release gate.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--extract", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {
        "manifest": args.manifest,
        "retrieval": args.retrieval,
        "extract": args.extract,
        "answers": args.answers,
        "review_a": args.review_a,
        "review_b": args.review_b,
        "comparison": args.comparison,
    }
    report = finalize(*(_load(path) for path in inputs.values()))
    report["input_sha256"] = {name: _sha(path) for name, path in inputs.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
