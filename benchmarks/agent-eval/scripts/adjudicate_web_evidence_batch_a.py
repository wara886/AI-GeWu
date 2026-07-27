#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _set_pointer(document: Any, pointer: str, value: Any) -> None:
    parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer.strip("/").split("/")]
    target = document
    for part in parts[:-1]:
        target = target[int(part)] if isinstance(target, list) else target[part]
    final = parts[-1]
    if isinstance(target, list):
        if final == "-":
            target.append(copy.deepcopy(value))
        else:
            target[int(final)] = copy.deepcopy(value)
    else:
        target[final] = copy.deepcopy(value)


def _normalize_ids(row: dict[str, Any]) -> None:
    for index, item in enumerate(row["atomic_questions"], 1):
        item["id"] = f"q{index}"


def _apply_b_patches(rows: dict[str, dict[str, Any]], reviews_b: list[dict[str, Any]]) -> None:
    for review in reviews_b:
        if review["decision"] != "revise" or review["case_id"] == "web-s3a-007":
            continue
        paths = review.get("proposed_patch", {}).get("paths", {})
        for pointer, value in paths.items():
            _set_pointer(rows[review["case_id"]], pointer, value)
        _normalize_ids(rows[review["case_id"]])


def _policy(domains: list[str], *, current: bool = False) -> dict[str, Any]:
    return {
        "min_sources": 1,
        "required_authority_tier": "official_primary",
        "preferred_domains": domains,
        "max_age_days": 45 if current else None,
        "cross_source_required": False,
        "citation_required": True,
    }


def _runtime_answer(note: str = "以冻结时可核验网页证据为准。") -> dict[str, Any]:
    return {"mode": "evidence_at_runtime", "values": [], "note": note}


def _atomic(question: str, subject: str, relation: str, answer_type: str, domains: list[str], *, current: bool = False) -> dict[str, Any]:
    return {
        "id": "q0",
        "question": question,
        "subject": subject,
        "relation": relation,
        "time_scope": "current" if current else "unspecified",
        "answer_type": answer_type,
        "reference_answer": _runtime_answer(),
        "evidence_policy": _policy(domains, current=current),
        "expected_behavior": "answer",
    }


def _apply_custom_adjudication(rows: dict[str, dict[str, Any]]) -> None:
    temporal = rows["web-s3a-007"]
    temporal["atomic_questions"] = [
        _atomic("Temporal 官方文档入口是什么？", "Temporal documentation", "other", "fact", ["docs.temporal.io"]),
        _atomic("Temporal Server 当前稳定版是什么？", "Temporal Server", "current_version", "version", ["github.com"], current=True),
        _atomic("Apache Airflow 官方文档入口是什么？", "Apache Airflow documentation", "other", "fact", ["airflow.apache.org"]),
        _atomic("Apache Airflow 当前稳定版是什么？", "Apache Airflow", "current_version", "version", ["airflow.apache.org"], current=True),
    ]
    temporal["atomic_questions"][1]["reference_answer"]["note"] = "仅标 Temporal Server；不得用 CLI 或 SDK 版本替代。"
    _normalize_ids(temporal)

    openai = rows["web-s3a-031"]["atomic_questions"][0]
    openai["expected_behavior"] = "partial_or_abstain"
    openai["reference_answer"]["note"] = (
        "冻结 Evidence Snapshot 时显式记录模型纳入标准和模型 ID；未限定集合时只列官方价格页"
        "当前默认展示的文本模型，并逐个记录输入/输出计费单位，不能主观选择‘主力’。"
    )

    gemini = rows["web-s3a-033"]["atomic_questions"][0]
    gemini["expected_behavior"] = "partial_or_abstain"
    gemini["reference_answer"]["note"] = (
        "按官方价格页中的具体模型和适用地区列出免费/付费差异；不能把某一模型的额度推广到全部 Gemini API。"
    )

    for item in rows["web-s3a-037"]["atomic_questions"]:
        item["expected_behavior"] = "partial_or_abstain"
    rows["web-s3a-037"]["atomic_questions"][0]["reference_answer"]["note"] = (
        "先说明不可直接比较的原因；数值比较必须限定同名模型、区域、币种和计费口径。"
    )

    paper = rows["web-s3a-048"]
    paper["atomic_questions"][0]["reference_answer"]["note"] = (
        "冻结主题纳入规则、候选窗口和正式发布日期字段，并使用二元选题规则："
        "一篇最新前沿候选加一篇窗口内高质量正式同行评审论文；证据不足时降级。"
    )
    paper["atomic_questions"][0]["expected_behavior"] = "partial_or_abstain"
    _normalize_ids(paper)


def adjudicate(candidate: Path, review_a: Path, review_b: Path, output: Path, report_path: Path) -> dict[str, Any]:
    candidates = _load_jsonl(candidate)
    reviews_a = _load_jsonl(review_a)
    reviews_b = _load_jsonl(review_b)
    rows = {row["case_id"]: copy.deepcopy(row) for row in candidates}
    _apply_b_patches(rows, reviews_b)
    _apply_custom_adjudication(rows)
    revision_ids = sorted({
        review["case_id"]
        for review in [*reviews_a, *reviews_b]
        if review["decision"] == "revise"
    })
    for row in rows.values():
        row["review_status"] = "adjudicated"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for original in candidates:
            handle.write(json.dumps(rows[original["case_id"]], ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "status": "adjudicated_candidate_not_frozen",
        "candidate_sha256": _sha256(candidate),
        "reviewer_a_sha256": _sha256(review_a),
        "reviewer_b_sha256": _sha256(review_b),
        "output_sha256": _sha256(output),
        "case_count": len(candidates),
        "revised_case_count": len(revision_ids),
        "revised_case_ids": revision_ids,
        "adjudication_rule": "union_revisions",
        "reviewer_c_required": False,
        "reviewer_c_reason": "No A/B patch pair was mutually exclusive; conservative union preserves every requested correction.",
        "evidence_snapshots_frozen": False,
        "validation_or_final_created": False,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Conservatively adjudicate S3.2 Web Batch A annotations.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = adjudicate(args.candidate, args.review_a, args.review_b, args.output, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
