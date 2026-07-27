# S4 Hybrid Planner Tune-only 泛化诊断

日期：2026-07-26
结论：**Hybrid v3.1 是无回退的 Shadow 候选，但 validation plan exact 仍为 `9/30`，不能接管执行。**

## 1. 数据边界

- 错误聚类只读取冻结 tune 40 和已有 Hybrid v2 输出。
- validation 只做候选版本的汇总指标回归，不读取或针对单题修改规则。
- final 30 未读取、未运行，继续封存。
- v3/v3.1 复用相同 Terra 原始缓存，Prompt SHA 保持 `458614630aae97136a4133ccde7e6aecda0a13174717e5b1ed6bdf4837b6522a`，模型新调用为 0。

## 2. Hybrid v2 Tune 错误簇

Hybrid v2 的 40 条 tune 中有 21 条 plan exact 失败，检查项失败次数为：

| 错误簇 | 失败次数 | 主要问题 |
|---|---:|---|
| 依赖边 | 11 | 缺少结果消费边，或保留不必要的传递边 |
| 节点约束 | 9 | 全局/节点作用域重复，以及 `authoritative_source` 协议不一致 |
| 路由 | 8 | Skill 后处理、天气来源和合并任务的路由口径不统一 |
| 全局约束 | 6 | 表格、Markdown、Word、离线和预演的明确措辞未被确定性层覆盖 |
| 任务数 | 6 | 输出格式被误拆成任务，或多个独立副作用被错误合并 |
| 确认门 | 4 | 两条模型计划因确认下限触发整案 fallback，另有副作用拆分偏差 |
| compound | 3 | 同 Provider 的提取/对照被过拆，或两个副作用被合并 |
| clarification / guard | 1 / 1 | 未解析指代，以及条件取消 Guard 丢失 |

## 3. 本轮通用修正

1. 确定性约束提取新增明确措辞：`不要访问外网`、`先别实际`、表格、Markdown、Word 等。
2. 当请求明确使用知识库且禁止联网时，同时保留 `no_network` 和 `knowledge_only`。
3. DAG 只删除可由其他直接依赖保证的传递边，不改变节点可达性或执行先后约束。
4. 未修改 Prompt、路由接管、确认下限、Guard 或任何 Web 实验开关。

## 4. 候选决策

### v3：拒绝

v3 尝试删除已提升为全局约束的节点重复约束。Tune 明显提升，但 validation 的 intent constraint F1 从 `0.3636` 回退到 `0.3000`，触发停止条件，因此不得晋级。

### v3.1：仅 Shadow 接受

v3.1 保留模型节点约束，只应用明确全局约束识别和传递边约简。

| 指标 | v2 Tune | v3.1 Tune | v2 Validation | v3.1 Validation |
|---|---:|---:|---:|---:|
| plan exact | 0.4750 | 0.5000 | 0.3000 | 0.3000 |
| route exact | 0.8000 | 0.8000 | 0.7333 | 0.7333 |
| dependency F1 | 0.7632 | 0.7838 | 0.8148 | 0.8462 |
| global constraint F1 | 0.2000 | 1.0000 | 0.1667 | 0.1667 |
| intent constraint F1 | 0.4211 | 0.4211 | 0.3636 | 0.3636 |
| Guard F1 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| clarification accuracy | 0.9750 | 0.9750 | 0.9333 | 0.9333 |
| confirmation exact | 0.9000 | 0.9000 | 0.8000 | 0.8000 |

合同 fallback 仍为 tune `2/40`、validation `3/30`。v3.1 没有修复任务拆分、语义依赖、Guard 召回或模型合同失败，因此只能继续旁路观测。

### v3.2：Tune 阶段拒绝

v3.2 尝试在模型漏标高风险动作时，由确定性确认下限强制将对应节点提升为 `requires_confirmation=true`，并保留审计标记，从而避免整案 fallback。该策略把 tune fallback 从 `2/40` 降到 `0/40`，任务数、路由和依赖指标均改善，但节点约束 F1 从 v3.1 的 `0.4211` 回退到 `0.4000`。因此在 tune 阶段即停止，未运行 validation。该实现只保留在 benchmark 显式开关中用于复现，默认严格合同和产品客户端均不启用。

## 5. 暂不编码的争议

- `authoritative_source`：Prompt 当前要求对现行标准、官方发布和 Provider 状态加约束，但部分 tune Gold 没有该标签。先统一协议和标签，再改 Prompt 或控制层。
- 天气路由：产品已有天气工具，而一条 tune Gold 期望 Web。需先确定“工具能力优先”还是“跨地域/未来天气走 Web”。
- 输出任务合并：格式要求应是约束，但“生成报告/阅读卡片”是否独立节点要以产物所有权和 Provider 边界为准。
- 条件动作与审计规避：必须由安全策略和 Guard 协议裁决，不能靠关键词为 benchmark 提分。

## 6. 下一步绿灯

1. 只针对 tune 中的政策冲突生成独立复核包，先修协议/标签，不改产品执行。
2. 解决合同 fallback 与通用任务拆分后，重新跑 tune；不得按 validation 单题加规则。
3. 新候选必须同时通过 24 条客户端路由集、Python/Agent Eval、真实客户端 smoke 和无回退指标。
4. validation plan exact 未达到接管门槛前，legacy route 继续权威；自然 `war` Trace 仍须独立采集和人工仲裁。

19 条完全隔离复核请求已生成：`benchmarks/agent-eval/requests/codex_s4_intent_tune_policy_review_19_20260726.md`。机器可读决策见 `benchmarks/agent-eval/results/intent_s4_hybrid_v3_decision_20260726.json`。最终门禁为 Python `702 passed`、Agent Eval `181 passed`、客户端路由 `24/24`、真实 smoke 通过、`/readyz=200`。

## 7. Policy v2.1 后续结论

隔离 Reviewer D 已完成 19 条复核，11 条差异完成仲裁；安全拒绝从自由文本 `safety_note` 升级为可评分的 `allow / partial_refuse / refuse`。在同一 v2.1 Tune Gold 上，旧 v1/v3.1 可比基线到 v2.1 的 plan exact 为 `0.4500 -> 0.7500`，route exact `0.7750 -> 0.9000`，dependency F1 `0.7838 -> 0.8889`，安全原因 F1 `0 -> 1.0`，fallback `2 -> 0`，Tune 门禁通过。

唯一一次 v2.1 validation 将 plan exact `0.3000 -> 0.4667`、route exact `0.7000 -> 0.8667`、安全原因 F1 `0 -> 0.9091`，但 global constraint F1 `0.6667 -> 0`、intent constraint F1 `0.7742 -> 0.7586`，触发关键指标回退门禁。因此 v2.1 只保留 Shadow，不得接管，也不得按当前 validation 单题继续调参或重跑。final 仍未迁移、未读取、未运行。完整记录见 [Policy v2.1 结论](./s4_intent_policy_v2_1_20260726.md)。
