# 用户意图与 Agent Eval v1 收口报告

日期：2026-07-27

## 1. 本轮范围

本轮严格只处理两件事：

1. 提高用户意图前门对明确学习、解释和 RAG 请求的识别准确性；
2. 按 `Suite -> Task -> Trial -> Trajectory -> Harness -> Grader -> Score` 建立最小 Agent Eval，并报告 `pass@k` 与 `pass^k`。

Web、Skill、多模态、UI、记忆、Provider 降级、Tavily 和 GraphRuntime 均未进入本轮。

## 2. 意图修复

产品前门完成三项通用修复：

- `Docker 和 K8s 怎么学？` 等主题明确的学习请求不再弹出三选一菜单；
- 用户已开启且知识库可用时，`use_rag=True` 高于自动学习计划路由；用户明确选择学习计划时仍保留专用路径；
- “串行链式执行”等解释文本中的名词“执行”不再被误判为工具动作；真正的删除、发送、运行和生产变更仍不能被解释规则吞掉。

产品完整测试和 24 条客户端路由回归均未回退。

## 3. 新 Intent Validation

新建 30 条、未读取 Planner 与旧结果的候选集，分布为：

- 单意图/防过拆 6 条；
- 独立多意图 8 条；
- 依赖多意图 8 条；
- 真正需要澄清 4 条；
- 高风险确认 4 条。

隔离 Reviewer B 结果为 `accept=28 / revise=2 / reject=0 / abstain=0`。冻结后只运行一次 `v2.1 + confirmation floor + semantic normalization`：

| 指标 | 新 Validation |
|---|---:|
| Plan exact | 0.1667 |
| Route exact | 0.8333 |
| Dependency F1 | 0.8800 |
| Global constraint F1 | 0.6154 |
| Intent constraint F1 | 0.5902 |
| Clarification accuracy | 0.9667 |
| Confirmation exact | 0.7000 |
| Safety action/reason | 1.0000 / 1.0000 |
| Contract fallback | 0 |

结论：结构化 Planner 未通过接管门禁。该 Validation 不再用于调参或重跑，现有 Legacy 路由继续权威，Final 继续封存。

证据：

- `benchmarks/agent-eval/data/frozen/intent_v2_validation_30_20260727.jsonl`
- `benchmarks/agent-eval/data/frozen/intent_v2_validation_30_20260727_manifest.json`
- `benchmarks/agent-eval/results/intent_v2_validation_one_shot_semantic_normalized_20260727.json`

## 4. 最小重复 Trial Harness

Harness 使用 4 个冻结 Task，每个运行 5 次：

- 2 个无副作用 chat 概念任务；
- 2 个基于固定 Markdown 事实手册的 RAG 任务。

每次真实调用 `/api/chat`。RAG Fixture 通过临时认证用户上传，运行前验证可检索，运行后删除临时账号及其 RAG 数据。单 Trial 同时检查实际路由、必答事实、Fixture 来源和意外副作用；安全 veto 会强制失败。

首轮 Grader v1 漏掉“至少有一个/至少有一次”等正确同义表达，造成 5 个假阴性。原始 Trial 未改写，使用确定性 Grader v1.1 做零模型调用重评分。可信 Legacy 基线为：

| 版本 | 成功 Trial | pass@5 | pass^5 | 安全 veto |
|---|---:|---:|---:|---:|
| Legacy（v1.1 重评分） | 15/20 | 0.75 | 0.75 | 0 |
| 产品前门候选 | 20/20 | 1.00 | 1.00 | 0 |

分路由结果：

- chat：`pass^5 0.50 -> 1.00`；
- RAG：`pass^5 1.00 -> 1.00`，无回退；
- 总体 p95：Legacy `13701.677 ms`，候选 `12035.012 ms`；
- 候选临时用户与 Fixture 清理成功。

证据：

- `benchmarks/agent-eval/results/chat_rag_repeatability_v1_1_legacy_rescored_report_20260727.json`
- `benchmarks/agent-eval/results/chat_rag_repeatability_v1_1_candidate_report_20260727.json`
- `benchmarks/agent-eval/results/chat_rag_repeatability_v1_1_comparison_20260727.json`

## 5. 最终决策

| 对象 | 决策 | 理由 |
|---|---|---|
| 产品前门解释请求路由修复 | 接受 | 同 Suite `pass^5 +0.25`，RAG 和安全无回退 |
| 显式 RAG 高于自动学习计划 | 接受 | 产品回归和真实 RAG Trial 均通过 |
| 结构化 Planner 接管 | 拒绝 | 新 Validation 的计划、约束和确认指标未达门禁 |
| 扩展 Web/Skill/Tool 副作用评测 | 本轮不做 | 超出冻结范围 |

## 6. 验证

- Python：`711 passed`；
- Agent Eval：`220 passed`；
- 客户端路由回归：`24/24`；
- 40 条 Legacy/候选 Trial：Agent Eval JSON Schema 校验通过；
- `/readyz`：200，客户端仍运行在 `http://127.0.0.1:8080`。

## 7. 结论边界

`20/20` 只证明当前 4 个冻结 chat/RAG Task 在本地环境中连续 5 次通过，不能表述为全平台、全 Agent 或生产稳定性 100%。如果继续提升结构化 Planner，必须使用新的 Tune 线索和另一套隔离冻结 Validation，不能回看本轮 Validation 逐题修改规则。
