# S4 Web Answer Tune v5 隔离 Reviewer 请求

请在一个没有参与候选生成、没有读取 Planner/产品实现和旧 Reviewer 结论的新 Codex 任务中执行。

## 输入

- 候选：`benchmarks/agent-eval/results/web_s3_gold_v1_tune_answer_candidates_v5_extract_claim_guard_terra_20260724.jsonl`
- Schema：`benchmarks/agent-eval/schemas/web_answer_review.schema.json`
- 协议：`benchmarks/agent-eval/docs/s4_web_claim_evidence_protocol_20260724.md`

候选 SHA-256：`fbd8776c482e228b7ccdfc617134e47aa6ec66debf9b3bdd735597d22b075566`

## 审核边界

1. 逐条审核 20 个 `answer_id`，每个原子问题必须且只能出现一次。
2. 只根据候选内的 `answer`、`atomic_questions`、`sources`、`claim_evidence_records` 判断 Completeness、Relevance、Faithfulness。
3. 不得联网，不得运行产品代码，不得读取旧 Reviewer 文件或 validation/final。
4. `supported_source_urls` 只能使用对应 `atomic_id` 下已有 URL。
5. 摘录没有直接支持的用途、数字、日期、版本、状态枚举或因果关系必须列入 `unsupported_claims`。
6. 来源冲突必须逐项披露；泛称“存在歧义”但不说明冲突内容不能判 `accept`。
7. `must_abstain` 必须实际降级；Reviewer 不负责改写答案。
8. 这是 tune，不是 validation/final，不得把通过结果包装为发布成绩。

## 输出

输出到新的 JSONL，例如：

`benchmarks/agent-eval/inbox/reviewer_e_s4_web_answer_tune_v5_20260724.jsonl`

完成后运行：

```bash
apps/python-agent/.venv/bin/python \
  benchmarks/agent-eval/scripts/validate_web_answer_reviews.py \
  --candidates benchmarks/agent-eval/results/web_s3_gold_v1_tune_answer_candidates_v5_extract_claim_guard_terra_20260724.jsonl \
  --reviews benchmarks/agent-eval/inbox/reviewer_e_s4_web_answer_tune_v5_20260724.jsonl \
  --report benchmarks/agent-eval/results/reviewer_e_s4_web_answer_tune_v5_20260724_validation.json
```

返回 Decision counts、Atomic support counts、Reviewer 身份/模型、Review SHA-256 和验证状态。
