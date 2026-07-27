# S3.2 Web Evidence Snapshot 语义盲审指令

## 白名单

只允许读取：

1. `benchmarks/agent-eval/docs/s3_web_evidence_protocol_20260723.md`
2. `benchmarks/agent-eval/schemas/web_evidence_snapshot.schema.json`
3. `benchmarks/agent-eval/schemas/web_snapshot_review.schema.json`
4. `benchmarks/agent-eval/data/web_s3_adjudicated_61_20260723.jsonl`
5. `benchmarks/agent-eval/results/web_s3_snapshot_merged_unreviewed_20260723.jsonl`

禁止读取其他 Reviewer 文件、产品联网实现、Planner、历史答案和 gap report。禁止联网搜索或打开 URL；只依据快照中的标题、URL、域名和摘要审核“当前快照是否足以支持对应原子问题”。

## 决策

- `accept`：达到最少来源数，接受来源的摘要直接支持或反驳问题中的 Claim；
- `retry_targeted`：来源无关、摘要不支持或数量不足，需要换检索词/域名重试；
- `expected_gap`：问题本来就存在同名歧义或证据不足，且标注允许 `partial_or_abstain`；
- `pending_dependency`：快照已明确等待上游实体；
- `skipped_policy`：安全拒答或确定性规则正确地没有联网；
- `revise_policy`：来源本身合理，但标注的域名、最少来源数或时效策略不合理；
- `abstain`：仅在无法根据快照判断时使用。

必须把每个来源 URL 恰好归入 accepted 或 rejected，并在 `evidence_labels` 标为 supports/refutes/context_only/irrelevant。只有 supports/refutes 可进入 accepted。不要根据模型常识补齐摘要中没有的事实。

## 输出

按输入顺序输出恰好 89 行 JSONL。实际任务提示会指定 reviewer_id、输出路径和校验报告路径。禁止修改其他文件，禁止提交或推送 Git。完成后只汇报 decision counts、两个 SHA-256、校验状态和路径。
