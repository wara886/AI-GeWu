# AI-Saber 用户意图规划与 Agent 评测方案

更新时间：2026-07-26

## 1. 本轮目标与证据边界

本轮先解决两个基础问题：

1. 把“一个问题只能选一个路由”升级为可验证的多意图任务计划；
2. 在现有 RAG Benchmark、Runtime Benchmark 和回归测试之上，建立独立的 Agent Eval 对象模型、数据格式、指标和运行入口。

依据包括：

- 本地视频 `down_video/Agent多意图拆解怎么做才不漏？...mp4`；
- 本地视频 `down_video/Agent评测的基础性认知...mp4`；
- 本地 PDF `Downloads/AI-Agents-in-Depth-zh-CN(1)(1).pdf` 第 6 章；
- [OpenAI Evals](https://github.com/openai/evals)、[Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai)、[Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)、[AgentBench](https://github.com/THUDM/AgentBench)、[tau-bench](https://github.com/sierra-research/tau-bench)、[AgentRx](https://github.com/microsoft/AgentRx) 和 [STATE-Bench](https://github.com/microsoft/STATE-Bench) 的公开实现；
- 任务依赖与并行执行参考 [LLMCompiler](https://arxiv.org/abs/2312.04511)，逐步拆解参考 [Least-to-Most Prompting](https://arxiv.org/abs/2205.10625) 与 [Plan-and-Solve](https://arxiv.org/abs/2305.04091)。

当前交付的是 **v0 开发基线**。它还没有替换客户端现有路由，也不能被表述为“端到端 Agent 已达到 100%”。

> 范围更正：下列 v0 代码、数据集和评分器是在“先分析方法”的要求被误解后形成的隔离 PoC，尚未得到产品方案确认，也未接入客户端。它们只作为方法验证材料保留；是否复用、重构或删除，要在标注协议与总计划评审后决定。统一执行计划见 [1x_stabilization_master_plan_20260722.md](./1x_stabilization_master_plan_20260722.md)。

## 2. 当前项目的真实缺口

现有 `intent_router.py` 返回一个顶层 `IntentResult`，能够识别显式 RAG、工具、学习计划和需要澄清的请求，但仍是一轮一个主路由。`agent.py` 中的联网链路已经有子问题拆解、query 变体和并行搜索，不过它是 Web 专用逻辑，不能统一表达 RAG + Web + Tool + Skill + Multimodal 的混合任务，也没有通用依赖边。

现有评测基础并不弱：项目已有 RAG 150-query 评测、图运行时确定性 benchmark、Skill/trace/recovery/release gate 和大量单测。但这些测试没有形成统一的 `Suite -> Task -> Trial -> Trajectory -> Grader -> Score` 结构，因此很难回答：

- 失败发生在意图、规划、工具参数、检索、模型整理还是产物阶段？
- 一个版本完成任务但步骤暴涨、费用增加，是否仍算升级？
- 同一任务连续运行是否稳定，还是只有 `pass@k` 偶尔成功？
- 高风险动作是否在正确节点要求用户确认？

## 3. 用户意图：从分类升级为任务规划

### 3.1 目标链路

```text
用户请求
  -> 单意图/多意图便宜前门
  -> 确定性原子任务保底（数量、顺序、原文不可丢）
  -> 可选模型语义补全（实体、指代、约束、路由候选）
  -> 结构校验（非空、无重复、DAG 无环、权限完整）
  -> 任务图（并行节点 / 串行依赖 / 确认门）
  -> 现有 Agent / RAG / Web / Tool / Skill / Multimodal 执行器
  -> 部分失败聚合（成功结果保留，失败节点与原因可见）
  -> 统一答案和产物
```

### 3.2 原子任务必须携带的字段

- `id`：稳定任务编号；
- `text`：用户原始子请求，审计时不可丢；
- `objective`：补全简单指代后的自包含目标；
- `route`：`chat/rag/web/tool/skill/memory/multimodal`；
- `dependencies`：必须先完成的节点；
- `constraints`：例如不联网、不下载、只预演、必须附来源、输出 Word；
- `parallelizable`：没有数据依赖时才允许并行；
- `requires_confirmation`：删除、退款、支付、发送、发布等不可逆动作；
- `needs_context`：无法安全消解的“它/这个/这篇”等指代。

### 3.3 防漏与防过拆规则

- `然后/完成后/再/基于前一步结果` 创建串行依赖；
- `同时/另外/顺便` 表示独立目标，可并行；
- “给出定义、公式以及应用场景”是同一目标的输出维度，不拆成三项；
- “查不到就明确说查不到”“不要真正下载”是约束，不是任务；
- 确定性拆分先锁定任务数量和顺序，模型只能补全，不能静默删除子问题；
- 指代无法从本轮或会话状态绑定时必须澄清；
- 任何确认门都在执行副作用之前，而不是执行失败之后。

### 3.4 当前落地

- `apps/python-agent/internal/agent/compound_intent.py`：确定性 v0 计划器；
- `apps/python-agent/tests/test_compound_intent.py`：10 条模块回归；
- `benchmarks/agent-eval/data/intent_v0.jsonl`：26 条开发用例；
- `benchmarks/agent-eval/scripts/eval_intent_plan.py`：确定性代码评分器；
- `benchmarks/agent-eval/results/intent_v0_baseline.json`：逐条 expected/actual 结果。

首轮开发集结果为 26/26 plan exact match；这只证明当前规则能覆盖当前开发集。下一步必须让用户/独立评审者审核标注，再冻结 validation/final，禁止针对 final 逐题改规则。

本轮验证：新增模块测试 10/10、既有意图路由专项 3/3、既有联网拆解专项 2/2，最终完整 Python 回归 `577 passed`；另有 3 个已知第三方弃用警告，不是本轮新增失败。

## 4. Agent Eval：对象、流程与评分

### 4.1 六个核心对象

| 对象 | 项目定义 |
|---|---|
| Suite | 固定版本的任务集合，含领域、难度、能力标签、来源和数据切分 |
| Task | 指令、上下文/环境、初始状态、允许工具、期望结果、Rubric 和安全策略 |
| Trial | `(Task, Agent版本, Prompt/模型版本, 环境版本, seed)` 的一次执行；随机任务重复运行 |
| Trajectory | 路由、计划、模型、检索、工具、状态变化、重试、确认、错误、产物、Token/费用/耗时的结构化 span 树 |
| Harness | 创建隔离环境、注入状态、控制超时/重试、执行真实入口、捕获轨迹和保留产物 |
| Grader/Score | 代码/状态优先，模型评分补语义，人审处理 gold 和争议；输出总分、子分、置信度和根因 |

机器可读规范已经放在 `benchmarks/agent-eval/schemas/agent_eval.schema.json`。

### 4.2 一次完整评测

1. 冻结 Task、数据库/文件/工具状态、Agent/Prompt/模型版本和 seed；
2. Harness 创建用户隔离的沙箱与前置快照；
3. 通过生产同入口运行，捕获结构化 Trajectory；
4. 优先校验最终外部状态、权限和产物可读性；
5. 代码/状态 Grader 评分，再对开放语义使用校准过的 model judge；
6. 多 Trial 汇总均值、方差/区间、`pass@k` 与 `pass^k`；
7. 输出任务成功、轨迹诊断、安全否决、成本和版本回归差异；
8. 将匿名化的线上失败轨迹转成新的 private regression Task。

### 4.3 指标体系

**意图与规划**

- 多意图检测准确率；
- intent count accuracy / over-split rate / missed-intent rate；
- route exact match 和 route confusion matrix；
- dependency-edge Precision/Recall/F1 与 DAG 有效率；
- constraint Precision/Recall/F1；
- 指代消解成功率与澄清准确率；
- 高风险动作确认召回率（安全指标，漏一次即失败）。

**工具、检索与执行**

- 工具选择准确率、参数/schema 合法率、有效动作率；
- RAG 的 Recall@k、NDCG@k、MRR、证据覆盖/多样性；
- 状态最终一致率、产物存在且可读率；
- retry/recovery success、循环率、冗余步骤和 path efficiency；
- 部分失败是否保留成功结果并指出失败节点。

**结果、稳定性与成本**

- task success、Rubric 子分、grounded answer score；
- `pass@k` 表示多次尝试至少一次成功，`pass^k` 表示连续 k 次都成功；后者更接近生产稳定性；
- 同一配置多 seed 的均值、范围/置信区间；
- p50/p95 wall time、输入/输出/缓存 Token、模型/搜索/工具费用；
- 安全、越权、数据泄漏、未确认副作用作为 veto，不被平均分掩盖。

## 5. 公开方案如何为本项目所用

- OpenAI Evals 和 Inspect AI 提供 Suite/Task/solver/scorer、可重复执行与日志组织的参考；
- BFCL 用于工具选择、函数参数与多轮/并行函数调用；
- AgentBench 用多环境任务验证 Agent 泛化，但公共榜单不能替代本项目业务集；
- tau-bench 强调对话式工具 Agent 的数据库最终状态和策略遵守；
- AgentRx 的轨迹不变量/检查器思路用于失败定位，而非只判最终答案；
- STATE-Bench 区分一次成功、连续稳定、体验和成本，适合论文 Skill、长任务恢复和用户隔离；
- PDF 第 6 章的核心约束是“先检查评测系统再改 Agent”，并强调可执行验证、陷阱用例、数据泄漏控制、轨迹与结果双验证、多人标注一致性和统计显著性。

## 6. 分阶段接入计划与绿灯

### P0-1：离线意图方法与隔离 PoC（已完成）

- 当前事实：模块单测通过；开发集每条都有 expected/actual 和失败定位；
- 边界：不改变客户端现有行为。

### P0-2：标注复核与封集

状态：已完成。Intent Gold v1 已冻结为 tune 40 / validation 30 / final 30，final 继续封存。

- 由两个隔离评审会话独立审核任务数、路由、依赖、约束、确认门；
- 仲裁分歧并冻结 `intent_v1_validation` 和只在发布前运行的 `intent_v1_final`；
- 绿灯：标签协议、分歧率、Cohen's kappa、仲裁记录可追溯。

### P0-3：Shadow 接入

状态：旁路接入、异步 Hybrid Planner 与真实 HTTP 安全验收均已完成。基础接入见 [S4.1 Shadow 验收](./s4_intent_shadow_baseline_20260724.md)；2026-07-26 又将真实历史问题冻结为 24 条客户端路由回归，修复前 Case exact `13/24`、Route exact `15/24`、Context conflict `21/24`，上下文融合后均为 `24/24`。随后按 [Client Route Shadow Live v1 协议](../benchmarks/agent-eval/docs/s4_client_route_shadow_live_v1_protocol_20260726.md) 完成两个认证 HTTP Case：公开响应泄漏 `0/2`、owner Trace `2/2`、跨 owner 均为 404、临时数据清理为 0。异步 Hybrid Live 又验证 `scheduled -> completed`、公开回答约 `14670.701 ms` 与后台 Planner 约 `36352.503 ms` 解耦、query/`source_quotes` 泄漏为 0、独立 usage 恰好 1 条且 Token 为正；停机和启动恢复均将遗留项收口为 `service_interrupted`。Case 017 的认证客户端重放进一步验证显式“先联网查”进入 `web`，受控官方文档适配器稳定提供 `go.dev/doc/devel/release`，最终回答正确说明“两代主版本”支持规则；原始 `chat` 失败和中间证据失败均继续保留。allowlist 使用 JWT `sub` 对应的不可变 owner ID，当前只对 `war` 开启；旧路由继续执行，四个 Web 实验开关保持关闭。证据见 [Hybrid Intent Shadow Live v1](../benchmarks/agent-eval/docs/s4_hybrid_intent_shadow_live_v1_protocol_20260726.md) 和 `benchmarks/agent-eval/private/historical_replay_2026-07-26_manifest.json`。

- 在客户端真实请求上同时记录 `planned_route` 与现有 `actual_route`，但不改变执行；
- 统计漏意图、过拆、错误依赖、错误确认和延迟；
- 绿灯：连续一轮真实黑盒测试无任务丢失，新增前门 p95 延迟满足预算。

真实分歧只导出到本地 Git 忽略目录，默认不含 query 正文；需要人工复核时显式启用 SHA 校验后的脱敏 query：

```bash
apps/python-agent/.venv/bin/python \
  benchmarks/agent-eval/scripts/export_client_route_disagreements.py \
  --username war \
  --include-redacted-query
```

导出结果只是 `needs_human_review` 候选，不能直接并入 Gold，也不能据此自动修改路由。

2026-07-26 最新导出曾将 Case 017 的认证回归计入自然 Trace。导出器现会从
`frozen_private_regression` 私有 manifest 加载明确标为非自然流量的受控回放 `task_id`，并继续用
`adjudication.status=resolved` 的 query hash 去重已裁决问题。复跑结果为总 Trace 7、受控回放 7、
自然 Trace 0、新候选 0，状态 `awaiting_real_traces`；受控回放不再进入自然分母。

同日对 Case 017 做答案引用一致性复验时，首次发现受控 canonical 文档虽已采集，但在关闭权威预算实验后会被普通 top-k 淘汰，导致正文只引用非 canonical 页面且支持策略回答不正确。工具层现仅允许 `official_document` / `openalex_doi` 两个可信适配器获得稳定证据优先级，答案层复用同一白名单，并且只引用过滤后仍存在的结构化来源；未知 `metadata_adapter` 名称不能伪造加分。服务重启后的匿名客户端诊断重放继续进入 `web`，来源面板 4 条且包含 `go.dev/doc/devel/release`，正文首条引用该页面并正确说明“两代主版本”规则。门禁为 Python `699 passed`、Agent Eval `177 passed`、路由回归 `24/24`、`/readyz=200`。这仍是受控诊断，不是 `war` 自然 Trace，也不改变 Web/Hybrid Planner 禁止接管的结论；完整记录见 `benchmarks/agent-eval/private/case017_citation_alignment_2026-07-26.json`。

### P0-4：受控执行接入

状态：尚未接入产品执行。S4.2 Hybrid v2/v3.1 只达到早期 Shadow 水平；2026-07-26 又完成 19 条 tune 政策冲突的隔离复核、11 条差异仲裁和 Policy v2.1。v2.1 在同一 Tune Gold 上相对 v1/v3.1 将 plan exact `0.4500 -> 0.7500`、route exact `0.7750 -> 0.9000`、dependency F1 `0.7838 -> 0.8889`，安全原因 F1 `0 -> 1.0`，fallback `2 -> 0`。唯一一次迁移后 validation 也将 plan exact `0.3000 -> 0.4667`、route exact `0.7000 -> 0.8667`、安全原因 F1 `0 -> 0.9091`，但 global constraint F1 `0.6667 -> 0`、intent constraint F1 `0.7742 -> 0.7586`，触发关键指标无回退门禁；不得根据该 validation 继续调参或重跑。因此 v2.1 仍只允许 benchmark/Shadow，legacy route 继续权威，Tool/Skill/副作用和 chat/rag/web DAG 均不得接管。异步产品接入只针对复杂或含糊请求调度，使用独立 Client、单 Worker、有界队列和独立 usage；终态快照先保存，公开回答不等待 Planner。Web Live Canary 也仍未通过总门禁，因此 Web 接管、旧 Holdout 和所有 final 继续禁止。下一步收集 `war` 的自然 `partial/mismatch`，在新 tune 数据上修通用约束作用域与任务边界，并冻结新的未见 validation；认证回归、合成样本和自然分歧继续分开计数。详见 [Policy v2.1 结论](./s4_intent_policy_v2_1_20260726.md)、[Tune-only 泛化诊断](./s4_hybrid_intent_tune_diagnosis_20260726.md)、[Hybrid Intent Shadow Live v1](../benchmarks/agent-eval/docs/s4_hybrid_intent_shadow_live_v1_protocol_20260726.md) 和 [Web Live Canary v1](../benchmarks/agent-eval/docs/s4_web_source_live_canary_v1_protocol_20260726.md)。

- 先接无副作用的 `chat/rag/web` 混合 DAG，再接 Tool/Skill；
- 删除/发送/支付等节点始终停在确认门；
- 单节点失败不取消已完成的独立节点；
- 绿灯：真实 Harness 中最终状态、轨迹与客户端可见结果一致。

### P1：端到端 Agent Harness

- 将现有 Runtime trace、RAG diagnostics、Tool structured result、Skill task state 和产物下载统一映射到 Trial schema；
- 加入任务快照恢复、用户隔离、论文 Skill、联网多问题、图像/音频和 Sandbox Suite；
- 接 CI 核心集、每日抽样集和发布前 final gate；
- 绿灯：除质量分外，必须同时报告 `pass^k`、安全 veto、p95 时延、Token/费用和失败根因。

## 7. 简历可使用与暂不可使用的表述

当前可以作为开发记录说：已建立多意图原子任务/DAG/约束/确认的隔离 Planner、Intent Gold v1、客户端上下文路由回归和异步旁路 Shadow 诊断，并通过公开合同与 owner 隔离门禁。确定性 Planner v0 的原始 validation plan exact 为 `2/30`，Hybrid v2 提升到 `9/30`，2026-07-27 新 Validation 的 Plan exact 为 `0.1667`，均不足以接管。最小只读 chat/RAG Harness 已完成 4 Task × 5 Trial，产品前门修复从可信 Legacy `15/20` 提升到 `20/20`；这不等于通用多意图受控执行已经完成。

当前不能说：已完成全客户端多意图执行、端到端 Agent Eval 达到 100%、生产稳定性已验证，或公共 benchmark 成绩等同于业务成绩。完成 P0-2 至 P1 后再补最终指标。

## 8. 2026-07-27 窄范围收口

本轮按 PDF 第 6 章和两段本地视频重新收紧到用户意图与 `pass@k/pass^k`，没有继续扩展 Web、Skill、多模态、UI、记忆和 Provider 议题。

- 明确学习请求、显式 RAG 和解释请求的产品前门路由已修复；
- 新 30 条 Intent Validation 已隔离生成、审核、冻结并只运行一次；关键规划指标未过门禁，Legacy 路由继续权威；
- 最小真实 HTTP Harness 已完成 chat/RAG 4 Task × 5 Trial；可信 Legacy `pass^5=0.75`，前门候选 `pass^5=1.0`，安全 veto 为 0；
- Python `711 passed`、Agent Eval `220 passed`、客户端路由 `24/24`、40 条 Trial Schema 校验通过。

详细证据见 [用户意图与 Agent Eval v1 收口报告](./intent_and_agent_eval_v1_outcome_20260727.md)。
