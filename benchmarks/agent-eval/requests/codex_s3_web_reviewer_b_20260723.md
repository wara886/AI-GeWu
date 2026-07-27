# S3.2 Web Evidence Batch A：隔离 Reviewer B 指令

## 任务边界

你是 Reviewer B。只允许读取：

1. `benchmarks/agent-eval/docs/s3_web_evidence_protocol_20260723.md`
2. `benchmarks/agent-eval/schemas/web_evidence_case.schema.json`
3. `benchmarks/agent-eval/schemas/web_evidence_review.schema.json`
4. `benchmarks/agent-eval/inbox/codex_s3_web_batch_a_20260723.jsonl`

禁止读取 Reviewer A、产品 Planner、联网实现、测试期望、历史 gap map 和产品运行输出。不要运行候选问题，不要联网搜索答案。本轮只审核标注方法是否正确，不验证实际网页事实。

## 审核维度

逐条独立检查：

- 原始问题是否被完整且不过度地拆成原子问题；
- `subject/relation/time_scope/answer_type` 是否明确；
- 稳定事实与动态事实的 `reference_answer.mode` 是否合理；
- 来源等级、优先域名、来源数和新鲜度是否足以支持结论；
- 冲突、缺实体、隐私、提示注入和未来事实是否正确降级；
- 标注是否会诱导模型把意向、传闻、旧信息或搜索摘要写成确定事实。

## 输出

输出恰好 61 行 JSONL，顺序与候选文件一致，写入：

`benchmarks/agent-eval/inbox/reviewer_b_s3_web_batch_a_20260723.jsonl`

每行严格符合 `web_evidence_review.schema.json`：

```json
{"case_id":"web-s3a-001","reviewer_id":"isolated-reviewer-b","reviewer_model":"实际模型名称","decision":"accept","confidence":0.9,"issue_codes":[],"rationale":"...","proposed_patch":{}}
```

`revise` 必须提供 issue_codes 和 JSON Merge Patch 风格的路径/值建议；`accept` 的 issue_codes 和 proposed_patch 必须为空。无法判断时用 `abstain`，不得猜测。

完成后运行：

```bash
apps/python-agent/.venv/bin/python \
  benchmarks/agent-eval/scripts/validate_web_evidence_reviews.py \
  --candidate benchmarks/agent-eval/inbox/codex_s3_web_batch_a_20260723.jsonl \
  --review benchmarks/agent-eval/inbox/reviewer_b_s3_web_batch_a_20260723.jsonl \
  --report benchmarks/agent-eval/inbox/reviewer_b_s3_web_batch_a_20260723_validation.json
```

只汇报 decision counts、两个 SHA-256、校验状态和文件路径。不要提交或推送 Git。
