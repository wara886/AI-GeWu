#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


PROTECTED_PATHS = {"/case_id", "/split", "/source", "/provenance"}


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _by_case(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    mapped = {row["case_id"]: row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError("duplicate case_id")
    return mapped


def _patch_paths(review: dict[str, Any]) -> dict[str, Any]:
    if review["decision"] != "revise":
        return {}
    paths = review.get("proposed_patch", {}).get("paths")
    if not isinstance(paths, dict) or not paths:
        raise ValueError(f"{review['case_id']}: revise review requires proposed_patch.paths")
    return paths


def _set_pointer(document: Any, pointer: str, value: Any) -> None:
    if not pointer.startswith("/") or pointer in PROTECTED_PATHS:
        raise ValueError(f"unsafe JSON Pointer: {pointer}")
    parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]
    target = document
    for part in parts[:-1]:
        if isinstance(target, list):
            target = target[int(part)]
        elif isinstance(target, dict) and part in target:
            target = target[part]
        else:
            raise ValueError(f"JSON Pointer does not exist: {pointer}")
    final = parts[-1]
    if isinstance(target, list):
        index = int(final)
        if index < 0 or index >= len(target):
            raise ValueError(f"JSON Pointer list index out of range: {pointer}")
        target[index] = copy.deepcopy(value)
    elif isinstance(target, dict) and final in target:
        target[final] = copy.deepcopy(value)
    else:
        raise ValueError(f"JSON Pointer does not exist: {pointer}")


def build_packet(
    candidates: list[dict[str, Any]],
    reviews_a: list[dict[str, Any]],
    reviews_b: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_a = _by_case(reviews_a)
    by_b = _by_case(reviews_b)
    candidate_ids = {row["case_id"] for row in candidates}
    if set(by_a) != candidate_ids or set(by_b) != candidate_ids:
        raise ValueError("review case IDs must exactly match candidate case IDs")
    packet = []
    for candidate in candidates:
        case_id = candidate["case_id"]
        left = by_a[case_id]
        right = by_b[case_id]
        if left["decision"] == right["decision"] == "accept":
            continue
        paths_a = _patch_paths(left)
        paths_b = _patch_paths(right)
        common = sorted(set(paths_a) & set(paths_b))
        conflicts = [path for path in common if paths_a[path] != paths_b[path]]
        packet.append({
            "case_id": case_id,
            "candidate": candidate,
            "reviewer_a": left,
            "reviewer_b": right,
            "patch_analysis": {
                "same_value_paths": [path for path in common if path not in conflicts],
                "conflicting_paths": conflicts,
                "reviewer_a_only_paths": sorted(set(paths_a) - set(paths_b)),
                "reviewer_b_only_paths": sorted(set(paths_b) - set(paths_a)),
            },
            "reviewer_c_contract": (
                "accept keeps the original candidate; revise supplies the complete final JSON Pointer patch; "
                "abstain excludes the case from the freeze pool"
            ),
        })
    return packet


def finalize(
    candidates: list[dict[str, Any]],
    reviews_a: list[dict[str, Any]],
    reviews_b: list[dict[str, Any]],
    reviews_c: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_a = _by_case(reviews_a)
    by_b = _by_case(reviews_b)
    by_c = _by_case(reviews_c)
    packet = build_packet(candidates, reviews_a, reviews_b)
    required_c = {row["case_id"] for row in packet}
    if set(by_c) != required_c:
        missing = sorted(required_c - set(by_c))
        extra = sorted(set(by_c) - required_c)
        raise ValueError(f"Reviewer C coverage mismatch; missing={missing}, extra={extra}")

    accepted: list[dict[str, Any]] = []
    resolutions: list[dict[str, Any]] = []
    for candidate in candidates:
        case_id = candidate["case_id"]
        left = by_a[case_id]
        right = by_b[case_id]
        if left["decision"] == right["decision"] == "accept":
            final_decision = "accept"
            final_case = copy.deepcopy(candidate)
            reviewer_c_decision = None
        else:
            third = by_c[case_id]
            reviewer_c_decision = third["decision"]
            final_decision = "revised" if third["decision"] == "revise" else third["decision"]
            final_case = copy.deepcopy(candidate)
            if third["decision"] == "revise":
                for pointer, value in _patch_paths(third).items():
                    _set_pointer(final_case, pointer, value)
            elif third["decision"] == "abstain":
                final_case = None

        if final_case is not None:
            final_case["review_status"] = "adjudicated"
            accepted.append(final_case)
        resolutions.append({
            "case_id": case_id,
            "reviewer_a_decision": left["decision"],
            "reviewer_b_decision": right["decision"],
            "reviewer_c_decision": reviewer_c_decision,
            "final_decision": final_decision,
            "eligible_for_freeze": final_case is not None,
        })
    return accepted, resolutions


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and finalize generic Web holdout adjudication.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--review-c", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resolution", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    candidates = _load(args.candidate)
    reviews_a = _load(args.review_a)
    reviews_b = _load(args.review_b)
    packet = build_packet(candidates, reviews_a, reviews_b)
    _write_jsonl(args.packet, packet)
    report: dict[str, Any] = {
        "status": "third_review_required" if packet else "ready_to_freeze",
        "candidate_sha256": _sha(args.candidate),
        "reviewer_a_sha256": _sha(args.review_a),
        "reviewer_b_sha256": _sha(args.review_b),
        "adjudication_packet_sha256": _sha(args.packet),
        "candidate_count": len(candidates),
        "third_review_case_count": len(packet),
        "third_review_case_ids": [row["case_id"] for row in packet],
        "validation_or_final_created": False,
    }
    if args.review_c:
        if not args.output or not args.resolution:
            parser.error("--review-c requires --output and --resolution")
        accepted, resolutions = finalize(candidates, reviews_a, reviews_b, _load(args.review_c))
        _write_jsonl(args.output, accepted)
        _write_jsonl(args.resolution, resolutions)
        report.update({
            "status": "adjudicated_candidate_not_frozen",
            "reviewer_c_sha256": _sha(args.review_c),
            "output_sha256": _sha(args.output),
            "resolution_sha256": _sha(args.resolution),
            "eligible_case_count": len(accepted),
            "excluded_case_count": len(candidates) - len(accepted),
        })
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
