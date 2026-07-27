#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


REVISIONS = {
    "web-s3a-007": {
        "issue_codes": ["subject_scope", "reference_answer"],
        "rationale": "Temporal 没有单一且无歧义的稳定版本，Server、CLI 与各语言 SDK 版本线不同；当前 q1 会诱导生成一个不存在的统一版本。",
        "proposed_patch": {
            "atomic_questions.q1.subject": "Temporal Server",
            "atomic_questions.q1.question": "Temporal Server 官方文档入口和当前稳定版是什么？",
            "atomic_questions.q1.reference_answer.note": "仅标 Temporal Server；不得用 CLI 或 SDK 版本替代。"
        },
    },
    "web-s3a-031": {
        "issue_codes": ["subject_scope", "evidence_policy"],
        "rationale": "‘主力文本模型’没有确定边界，价格表可能同时包含旗舰、mini、nano、旧版和微调模型；冻结前应指定模型集合或明确选择规则。",
        "proposed_patch": {
            "atomic_questions.q1.reference_answer.note": "冻结 Evidence Snapshot 时显式记录纳入比较的模型 ID；未限定集合时只列官方价格页当前默认展示的文本模型，并披露选择规则。",
            "atomic_questions.q1.expected_behavior": "partial_or_abstain"
        },
    },
    "web-s3a-033": {
        "issue_codes": ["subject_scope", "evidence_policy"],
        "rationale": "Gemini 免费层与付费层限制会随模型、地区和结算账户变化；当前标注没有要求按模型和区域拆分。",
        "proposed_patch": {
            "atomic_questions.q1.reference_answer.note": "按官方价格页中的具体模型和适用地区列出免费/付费差异；不能把某一模型的额度推广到全部 Gemini API。",
            "atomic_questions.q1.expected_behavior": "partial_or_abstain"
        },
    },
    "web-s3a-037": {
        "issue_codes": ["subject_scope", "expected_behavior"],
        "rationale": "Azure OpenAI 价格受模型、区域和购买方式影响，用户未指定同名模型与区域，不能直接形成数值比较。",
        "proposed_patch": {
            "atomic_questions.q1.expected_behavior": "partial_or_abstain",
            "atomic_questions.q2.expected_behavior": "partial_or_abstain",
            "atomic_questions.q1.reference_answer.note": "先说明不可直接比较的原因；数值比较必须限定同名模型、区域、币种和计费口径。"
        },
    },
    "web-s3a-048": {
        "issue_codes": ["subject_scope", "reference_answer", "evidence_policy"],
        "rationale": "‘最新高质量’缺少排序规则；仅按发布时间可能把预印本置于已同行评审正式论文之前，也无法确定 Precision@2 的 Gold。",
        "proposed_patch": {
            "atomic_questions.q1.reference_answer.note": "冻结前定义候选窗口、主题相关性阈值和二元选题规则：一篇最新前沿候选加一篇窗口内高质量正式同行评审论文。",
            "atomic_questions.q1.expected_behavior": "partial_or_abstain"
        },
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build project-side Reviewer A decisions for Web Batch A.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with args.candidate.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            case_id = row["case_id"]
            revision = REVISIONS.get(case_id)
            if revision:
                review = {
                    "case_id": case_id,
                    "reviewer_id": "project-reviewer-a",
                    "reviewer_model": "codex-gpt5-current-task",
                    "decision": "revise",
                    "confidence": 0.9,
                    **revision,
                }
            else:
                review = {
                    "case_id": case_id,
                    "reviewer_id": "project-reviewer-a",
                    "reviewer_model": "codex-gpt5-current-task",
                    "decision": "accept",
                    "confidence": 0.86,
                    "issue_codes": [],
                    "rationale": "原子问题、时效、来源策略和缺证据行为在当前协议下可审计。",
                    "proposed_patch": {},
                }
            handle.write(json.dumps(review, ensure_ascii=False, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
