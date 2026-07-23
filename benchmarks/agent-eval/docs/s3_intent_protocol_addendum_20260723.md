# S3 Intent 标注协议增补 v1.0

日期：2026-07-23
状态：S3.0 正式生效

本增补不修改 Claude 交接的 `annotation_protocol.md` 原始草案。原草案第 2～6 节的路由词表、约束词表、拆分规则、对抗分类和安全口径继续适用；以下规则覆盖原草案中已经过期的状态、角色和 Split 描述。

## 1. 当前角色

| 角色 | S3 职责 |
|---|---|
| Claude 候选生成 lane | 只生成 `candidate/proposed`，不运行 Planner，不决定最终 split |
| Reviewer A | 项目侧隔离盲审，不读取 Reviewer B 结果 |
| Reviewer B | Claude 异族模型隔离盲审，不读取 Reviewer A 或 Planner 输出 |
| LLM-as-Judge | 只评开放答案的完整性、相关性和证据忠实度 |
| 项目确定性 Grader | 文件、DB、owner、副作用、参数、引用存在性、Token、费用、时延与安全 veto |

## 2. 数据生命周期

- 新数据必须从 `split=candidate, review_status=proposed` 开始。
- 完成 Schema/去重、双审和仲裁后，才允许分层转成 `tune/validation/final` 并设为 `review_status=frozen`。
- 现有 26 条同源和 30 条对抗数据已经用于开发，永久归为 legacy tune，不得转成 validation/final。
- 正式批次不得读取 Planner 输出或 gap-map 后修改标签。
- 候选、两个 reviewer、仲裁和冻结文件分别保存，不原地覆盖。
- `expected_constraints` 只记录对整个请求生效的显式约束；只约束某一节点的要求写入 `expected_intent_constraints`。例如“先预演，确认后执行”应标为 `{"i3":["dry_run"]}`，不能把 `dry_run` 错标为整个计划的全局约束。
- `knowledge_only`、`cite_sources`、`authoritative_source` 等约束必须由用户措辞明确表达，不能因为路由是 RAG/Web 就自动补上。数据源选择已经由 route 表达。

## 3. 当前批次

Claude Batch A 生成 120 条候选，A-J 各 12 条。结构与覆盖要求以 `intent_case.schema.json`、`s3_execution_protocol_20260723.md` 和请求单为准。
