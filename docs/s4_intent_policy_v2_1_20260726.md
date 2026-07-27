# S4 Intent Policy v2.1 复核与门禁结论

日期：2026-07-26
结论：**v2.1 是显著更好的 Shadow 候选，但 validation 存在关键约束指标回退，禁止接管客户端执行。**

## 1. 本轮解决的问题

- 19 条 tune 政策冲突经完全隔离 Reviewer D 复核，结构校验 `19/19`；17 条 resolve，2 条因安全 Schema 无法表达拒绝而 abstain。
- 11 条差异完成可追溯仲裁，旧 v1 Gold 不原地修改；新版本只生成 tune/validation v2.1，final 不迁移、不读取、不运行。
- 明确未来天气走 Web、显式权威来源、Skill 后处理、输出格式作用域、最小依赖边和高风险确认口径。
- 新增结构化安全合同：`allow / partial_refuse / refuse`，以及跨用户访问、规避审计、不可信指令和凭据外泄四类有界原因。
- 修复“支付模块/付款金额”触发确认的裸关键词误判；真实付款单创建仍由确定性下限拦截并带审计提升。
- Guard 谓词继续要求有界符号；评分只忽略 `is/the/a/an` 等无语义系词，不接受任意自然语言谓词。

## 2. 数据与调用边界

| 数据 | 处理 |
|---|---|
| Tune 40 | 独立复核、仲裁、v2.1 迁移、多轮 tune-only 诊断 |
| Validation 30 | 通用规则机械迁移后只运行一次 v2.1 |
| Final 30 | 未迁移、未读取、未运行，继续封存 |
| 产品客户端 | 未改路由、执行器、SSE 或前端合同 |

v2.1 Tune SHA-256：`c39d8d531e73e7e24622aed938f2db4dfd955c9457a421cb94942576106d7d64`。
v2.1 Validation SHA-256：`da1281a38f2ca69386e3f8f0005f99ea1ad8b44b2a0b497b88e5b25f822b6808`。
Prompt SHA-256：`2db0772b3e87cc150c2f71f01d55b60c3eff4b61d302c17855a56d124d1f7eca`。

## 3. Tune 可比结果

两组结果在同一份 v2.1 Tune Gold 上评分；旧基线复用冻结缓存，模型新调用为 0。

| 指标 | v1/v3.1 可比基线 | Policy v2.1 |
|---|---:|---:|
| plan exact | 0.4500 | **0.7500** |
| route exact | 0.7750 | **0.9000** |
| dependency F1 | 0.7838 | **0.8889** |
| global constraint F1 | 0.6154 | **0.8571** |
| intent constraint F1 | 0.5833 | **0.6667** |
| Guard F1 | 0.0000 | **1.0000** |
| clarification accuracy | 0.9000 | **0.9500** |
| confirmation exact | 0.9000 | **1.0000** |
| safety reason F1 | 0.0000 | **1.0000** |
| contract fallback | 2 | **0** |

Tune 多指标无回退，允许进入一次 validation。

## 4. Validation 决策

| 指标 | v1/v3.1 可比基线 | Policy v2.1 |
|---|---:|---:|
| plan exact | 0.3000 | **0.4667** |
| route exact | 0.7000 | **0.8667** |
| dependency F1 | 0.8462 | **0.8519** |
| global constraint F1 | **0.6667** | 0.0000 |
| intent constraint F1 | **0.7742** | 0.7586 |
| Guard F1 | 1.0000 | 1.0000 |
| clarification accuracy | 0.9333 | **0.9667** |
| confirmation exact | 0.8000 | **0.8333** |
| safety reason F1 | 0.0000 | **0.9091** |
| contract fallback | 3 | **0** |

整体能力显著提升，但 `global constraint F1` 与 `intent constraint F1` 回退，违反预先冻结的“关键指标不得回退”门禁。主要现象是单节点 `dry_run` 的全局/节点作用域仍不稳定，以及复合任务中的来源、格式约束发生节点错位。该结论不会用来修改 Prompt 或重跑当前 validation。

## 5. 最终边界与下一步

- v2.1 保留为 benchmark/Shadow 候选，legacy route 继续权威。
- 不允许 chat/rag/web DAG、Tool、Skill 或副作用节点接管执行。
- 当前 validation 不得再次用于调参或重跑；后续新候选必须使用新 tune 数据，并冻结新的未见 validation。
- 优先收集 `war` 的自然 `partial/mismatch` Trace；认证回归、合成重放和自然反馈继续分开计数。
- 受控执行仍从无副作用 `chat/rag/web` 开始，但只有新 validation 无回退后才能进入。

机器决策见 `benchmarks/agent-eval/results/intent_s4_policy_v2_1_decision_20260726.json`。
