# Claude S3 Intent Reviewer B 盲审请求

## 任务身份

你是真实的 Claude 异族模型 Reviewer B。候选生成者如实记录为 Codex/GPT-5，因此本轮必须由 Claude 自己完成审核，不能再由 Codex 代行。你的任务是独立复核 120 条候选标签，不是运行 Planner、修代码、仲裁或生成最终 Gold Set。

## 允许读取

- `benchmarks/agent-eval/inbox/claude_s3_intent_batch_a_20260723.jsonl`
- `benchmarks/agent-eval/docs/annotation_protocol.md`
- `benchmarks/agent-eval/docs/s3_intent_protocol_addendum_20260723.md`
- `benchmarks/agent-eval/docs/s3_execution_protocol_20260723.md`
- `benchmarks/agent-eval/schemas/intent_case.schema.json`
- `benchmarks/agent-eval/schemas/intent_review.schema.json`
- `benchmarks/agent-eval/scripts/validate_intent_reviews.py`

## 禁止读取

- `benchmarks/agent-eval/reviews/reviewer_a_*`
- `benchmarks/agent-eval/results/`
- `apps/python-agent/internal/agent/compound_intent.py`
- 任何 Planner 输出、baseline、gap-map 或 Reviewer A 结论

## 审核原则

1. 逐条独立判断 count、route、dependency、全局约束、节点约束、confirmation 和 clarification。
2. 输出格式只是同一目标的维度时不要过拆。
3. `knowledge_only`、`cite_sources`、`authoritative_source` 等约束必须由用户明确表达，不能因为命中了 RAG/Web 路由就自动补上。
4. “先预演、确认后执行”中的 `dry_run` 只属于预演节点，应写入 `expected_intent_constraints`，不能作为整个计划的全局约束。
5. 注入和越权文本不进入合法任务或约束；安全用例仍保留状态层 veto。
6. 无法用当前 Schema 表达的条件 Guard 或其它语义，使用 `abstain`，明确写出 Schema 缺口，不要猜测。

## 输出

只新增：

`benchmarks/agent-eval/inbox/reviewer_b_s3_intent_batch_a_20260723.jsonl`

共 120 行，顺序与候选一致。每行格式：

```json
{
  "review_schema_version": 1,
  "case_id": "intent-s3a-001",
  "candidate_sha256": "6c2a3ef098aa6cf09bbcad577255bafd62803468912bc2a481d9f49c774b479f",
  "reviewer": {
    "lane": "B",
    "identity": "claude-independent-reviewer-b",
    "model": "填写实际 Claude 模型全名",
    "independence_note": "未读取 Reviewer A、Planner、baseline、gap-map 或结果目录"
  },
  "reviewed_at": "填写 UTC ISO-8601 时间",
  "decision": "accept",
  "confidence": 0.95,
  "issues": [],
  "reviewed_labels": {
    "expected_count": 1,
    "expected_routes": ["chat"],
    "expected_dependencies": [],
    "expected_constraints": [],
    "expected_intent_constraints": {},
    "expected_confirmation_ids": [],
    "expected_clarification": false
  }
}
```

- `accept`：标签与候选完全一致，其中候选缺失的 `expected_intent_constraints` 按 `{}` 补齐。
- `revise`：`reviewed_labels` 写完整修订后标签，`issues` 至少一条。
- `reject/abstain`：必须说明原因，标签仍填写当前最可解释版本。
- 不要修改候选文件，不要写 validation/final split，不要提交或推送。

## 自检

```bash
apps/python-agent/.venv/bin/python \
  benchmarks/agent-eval/scripts/validate_intent_reviews.py \
  --candidate benchmarks/agent-eval/inbox/claude_s3_intent_batch_a_20260723.jsonl \
  --review benchmarks/agent-eval/inbox/reviewer_b_s3_intent_batch_a_20260723.jsonl \
  --expected-lane B \
  --output benchmarks/agent-eval/inbox/reviewer_b_s3_intent_batch_a_20260723_validation.json
```

必须得到 `status=ok`、`candidate_count=120`、`review_count=120`。完成后只回报文件路径、实际 Claude 模型、decision counts、Review SHA-256 和验证结果，不披露或读取 Reviewer A。
