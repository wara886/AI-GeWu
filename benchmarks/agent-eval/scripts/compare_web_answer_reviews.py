#!/usr/bin/env python3
"""Compare two isolated semantic review lanes for Web answer candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


DECISIONS = ("accept", "revise", "abstain")
SUPPORT = ("supported", "partial", "unsupported", "abstained", "missing")


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _kappa(left: list[str], right: list[str], labels: tuple[str, ...]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    counts_left = Counter(left)
    counts_right = Counter(right)
    expected = sum(
        (counts_left[label] / len(left)) * (counts_right[label] / len(right))
        for label in labels
    )
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def compare_reviews(path_a: Path, path_b: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows_a = _load(path_a)
    rows_b = _load(path_b)
    by_a = {str(row.get("answer_id") or ""): row for row in rows_a}
    by_b = {str(row.get("answer_id") or ""): row for row in rows_b}
    if len(by_a) != len(rows_a) or len(by_b) != len(rows_b):
        raise ValueError("review answer_id values must be unique")
    ids = sorted(set(by_a) | set(by_b))
    missing_a = sorted(set(by_b) - set(by_a))
    missing_b = sorted(set(by_a) - set(by_b))
    decisions_a: list[str] = []
    decisions_b: list[str] = []
    support_a: list[str] = []
    support_b: list[str] = []
    dual_accept: list[str] = []
    dual_revise: list[str] = []
    disagreements: list[dict[str, Any]] = []
    source_url_disagreements: list[dict[str, Any]] = []

    for answer_id in ids:
        if answer_id not in by_a or answer_id not in by_b:
            continue
        left = by_a[answer_id]
        right = by_b[answer_id]
        left_decision = str(left.get("decision") or "")
        right_decision = str(right.get("decision") or "")
        decisions_a.append(left_decision)
        decisions_b.append(right_decision)
        left_atomic = {
            str(item.get("atomic_id") or ""): item for item in left.get("atomic_reviews") or []
        }
        right_atomic = {
            str(item.get("atomic_id") or ""): item for item in right.get("atomic_reviews") or []
        }
        atomic_ids = sorted(set(left_atomic) | set(right_atomic))
        atomic_disagreements: list[dict[str, Any]] = []
        for atomic_id in atomic_ids:
            left_item = left_atomic.get(atomic_id) or {}
            right_item = right_atomic.get(atomic_id) or {}
            left_status = str(left_item.get("support_status") or "missing")
            right_status = str(right_item.get("support_status") or "missing")
            support_a.append(left_status)
            support_b.append(right_status)
            left_urls = sorted(set(left_item.get("supported_source_urls") or []))
            right_urls = sorted(set(right_item.get("supported_source_urls") or []))
            left_claims = sorted(set(left_item.get("unsupported_claims") or []))
            right_claims = sorted(set(right_item.get("unsupported_claims") or []))
            if left_urls != right_urls:
                source_url_disagreements.append({
                    "answer_id": answer_id,
                    "atomic_id": atomic_id,
                    "reviewer_a_urls": left_urls,
                    "reviewer_b_urls": right_urls,
                })
            if left_status != right_status or left_claims != right_claims:
                atomic_disagreements.append({
                    "atomic_id": atomic_id,
                    "reviewer_a_support": left_status,
                    "reviewer_b_support": right_status,
                    "reviewer_a_urls": left_urls,
                    "reviewer_b_urls": right_urls,
                    "reviewer_a_unsupported_claims": left_claims,
                    "reviewer_b_unsupported_claims": right_claims,
                })
        if left_decision == right_decision == "accept" and not atomic_disagreements:
            dual_accept.append(answer_id)
        elif left_decision == right_decision == "revise" and not atomic_disagreements:
            dual_revise.append(answer_id)
        if left_decision != right_decision or atomic_disagreements:
            disagreements.append({
                "answer_id": answer_id,
                "reviewer_a_decision": left_decision,
                "reviewer_b_decision": right_decision,
                "atomic_disagreements": atomic_disagreements,
                "reviewer_a_rationale": str(left.get("rationale") or ""),
                "reviewer_b_rationale": str(right.get("rationale") or ""),
            })

    decision_agreements = sum(a == b for a, b in zip(decisions_a, decisions_b))
    support_agreements = sum(a == b for a, b in zip(support_a, support_b))
    complete = not missing_a and not missing_b and len(decisions_a) == len(ids)
    all_dual_accept = complete and len(dual_accept) == len(ids)
    status = "pass" if all_dual_accept else ("error" if not complete else "needs_adjudication")
    report = {
        "status": status,
        "answer_count": len(decisions_a),
        "decision_agreement_count": decision_agreements,
        "decision_agreement_rate": round(decision_agreements / len(decisions_a), 6) if decisions_a else 0.0,
        "decision_cohen_kappa": round(_kappa(decisions_a, decisions_b, DECISIONS), 6),
        "atomic_review_count": len(support_a),
        "atomic_support_agreement_count": support_agreements,
        "atomic_support_agreement_rate": round(support_agreements / len(support_a), 6) if support_a else 0.0,
        "atomic_support_cohen_kappa": round(_kappa(support_a, support_b, SUPPORT), 6),
        "reviewer_a_counts": dict(sorted(Counter(decisions_a).items())),
        "reviewer_b_counts": dict(sorted(Counter(decisions_b).items())),
        "dual_accept_count": len(dual_accept),
        "dual_accept_answer_ids": dual_accept,
        "dual_revise_count": len(dual_revise),
        "dual_revise_answer_ids": dual_revise,
        "disagreement_count": len(disagreements),
        "source_url_disagreement_count": len(source_url_disagreements),
        "source_url_disagreements": source_url_disagreements,
        "missing_from_a": missing_a,
        "missing_from_b": missing_b,
        "review_a_sha256": hashlib.sha256(path_a.read_bytes()).hexdigest(),
        "review_b_sha256": hashlib.sha256(path_b.read_bytes()).hexdigest(),
        "freeze_allowed": all_dual_accept,
        "adjudication_rule": (
            "Freeze only when every candidate is dual-accept with identical atomic support and "
            "unsupported-claim sets. Different valid URL subsets remain audited but do not force adjudication."
        ),
        "final_split_executed": False,
    }
    return report, disagreements


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two isolated Web answer review lanes.")
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disagreements", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--adjudication-packet", type=Path)
    args = parser.parse_args()
    report, disagreements = compare_reviews(args.review_a, args.review_b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.disagreements.parent.mkdir(parents=True, exist_ok=True)
    args.disagreements.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in disagreements),
        encoding="utf-8",
    )
    if bool(args.candidates) != bool(args.adjudication_packet):
        raise ValueError("--candidates and --adjudication-packet must be provided together")
    if args.candidates and args.adjudication_packet:
        candidates = _load(args.candidates)
        candidate_map = {str(item.get("answer_id") or ""): item for item in candidates}
        if len(candidate_map) != len(candidates):
            raise ValueError("candidate answer_id values must be unique")
        disagreement_ids = [str(item["answer_id"]) for item in disagreements]
        missing = sorted(set(disagreement_ids) - set(candidate_map))
        if missing:
            raise ValueError(f"missing disagreement candidates: {missing}")
        packet = [candidate_map[answer_id] for answer_id in disagreement_ids]
        args.adjudication_packet.parent.mkdir(parents=True, exist_ok=True)
        args.adjudication_packet.write_text(
            "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in packet),
            encoding="utf-8",
        )
        report["adjudication_packet_count"] = len(packet)
        report["adjudication_packet_sha256"] = hashlib.sha256(
            args.adjudication_packet.read_bytes()
        ).hexdigest()
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] in {"pass", "needs_adjudication"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
