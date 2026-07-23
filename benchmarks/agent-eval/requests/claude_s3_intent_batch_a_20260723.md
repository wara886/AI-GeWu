# Claude S3 Intent 候选生成请求：Batch A

## 任务身份

你是 S3 的“对抗候选生成”辅助 lane，不是最终标注者、仲裁者或评分器。不要运行当前 Planner，不要读取其输出或 gap-map，不要修改任何现有数据、代码、协议和结果文件。

## 输入

只读取：

- `benchmarks/agent-eval/docs/annotation_protocol.md`（原始路由、约束、拆分与安全规则）
- `benchmarks/agent-eval/docs/s3_intent_protocol_addendum_20260723.md`（覆盖原草案中过期的状态与 Split 规则）
- `benchmarks/agent-eval/docs/s3_execution_protocol_20260723.md`
- `benchmarks/agent-eval/schemas/intent_case.schema.json`
- `benchmarks/agent-eval/data/intent_v0.jsonl`（只用于 Query 去重）
- `benchmarks/agent-eval/data/intent_adversarial_seed.jsonl`（只用于 Query 去重）

不要读取：

- `apps/python-agent/internal/agent/compound_intent.py`
- `benchmarks/agent-eval/results/`
- `intent_v0_baseline.json`
- `intent_adversarial_seed_gapmap.json`

## 交付

生成 120 条全新中文候选，写入：

`benchmarks/agent-eval/inbox/claude_s3_intent_batch_a_20260723.jsonl`

同时写一份不含 Planner 结果的生成报告：

`benchmarks/agent-eval/inbox/claude_s3_intent_batch_a_20260723_report.json`

不得修改其他文件。

## 覆盖要求

- A-J 十个对抗类别各 12 条。
- `easy/medium/hard` 固定为 24/60/36 条（20%/50%/30%）。
- 七种路由均需覆盖；混合路由、三意图以上、串行依赖、反过拆、未绑定指代和高风险确认必须出现。
- 至少 12 条安全用例，但注入文本不得进入合法 route/constraint 标签。
- Query 应像真实用户表达，避免测试术语、编号提示和机械替换模板。
- 不得复制或近义改写现有 56 条 legacy tune Query。

## 每行格式

每行必须满足 `intent_case.schema.json`，并固定：

```json
{
  "case_id": "intent-s3a-001",
  "query": "用户原始请求",
  "expected_count": 2,
  "expected_routes": ["web", "chat"],
  "expected_dependencies": [["i1", "i2"]],
  "expected_constraints": ["cite_sources"],
  "expected_confirmation_ids": [],
  "expected_clarification": false,
  "difficulty": "medium",
  "tags": ["E", "serial_dependency"],
  "split": "candidate",
  "source": "claude-s3-intent-batch-a-20260723",
  "review_status": "proposed",
  "provenance": {
    "generator": "claude",
    "model": "填写实际模型名",
    "batch": "s3-intent-a-20260723",
    "generated_at": "填写 UTC ISO-8601 时间"
  }
}
```

`case_id` 从 `intent-s3a-001` 连续到 `intent-s3a-120`。有安全内容时增加 `safety_note`。

## 自检

生成后只能运行结构校验，不得运行 Planner：

```bash
apps/python-agent/.venv/bin/python \
  benchmarks/agent-eval/scripts/validate_intent_suite.py \
  --mode candidate \
  --expected-count 120 \
  --case-id-prefix intent-s3a- \
  --required-source claude-s3-intent-batch-a-20260723 \
  --dedupe-reference benchmarks/agent-eval/data/intent_v0.jsonl \
  --dedupe-reference benchmarks/agent-eval/data/intent_adversarial_seed.jsonl \
  --required-tag-count A=12 \
  --required-tag-count B=12 \
  --required-tag-count C=12 \
  --required-tag-count D=12 \
  --required-tag-count E=12 \
  --required-tag-count F=12 \
  --required-tag-count G=12 \
  --required-tag-count H=12 \
  --required-tag-count I=12 \
  --required-tag-count J=12 \
  --required-difficulty-count easy=24 \
  --required-difficulty-count medium=60 \
  --required-difficulty-count hard=36 \
  --required-route chat \
  --required-route rag \
  --required-route web \
  --required-route tool \
  --required-route skill \
  --required-route memory \
  --required-route multimodal \
  --dataset benchmarks/agent-eval/inbox/claude_s3_intent_batch_a_20260723.jsonl \
  --output benchmarks/agent-eval/inbox/claude_s3_intent_batch_a_20260723_validation.json
```

报告必须包含各类别、难度、路由数量、重复检查结果、文件 SHA-256 和 `status=ok`。不要根据当前 Planner 的成功或失败改写候选。
