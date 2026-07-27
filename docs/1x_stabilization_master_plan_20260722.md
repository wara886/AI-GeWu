# AGI-Saber 1.x 稳定化、用户意图与 Agent 评测总计划

日期：2026-07-22
适用分支：`stabilize/1.x-retrieval-skill`
状态：执行中。S0、S1、S2 已完成并通过门禁；S3 三套先行 Suite 均已收口。Intent Gold v1 为 tune 40 / validation 30 / final 30；S4.2 Hybrid v2 的 validation plan exact 为 `0.3000`（`9/30`），只够旁路观测。Web v20 后的稳定来源身份已在未见 Live Canary 达到 URL 集合 exact `22/22`、Mean Jaccard `1.0`，但 Canary 总门禁因拆分 `4/7`、覆盖 `8/11`、no-search `0/1`、权威来源 `6/10` 和 run1 p95 `4602 ms` 失败，所以 Web 继续禁止接管。真实客户端 24 条路由回归已从 Case/Route/Context `13/24、15/24、21/24` 修复为 `24/24`；Intent Shadow v2 的认证 HTTP 安全门禁 `2/2` 通过。Case 017 又完成认证客户端三段证据冻结：原始 `chat` 失败、路由修复后证据失败、受控 `go.dev/doc/devel/release` 适配后路由与证据均通过。异步 Hybrid Planner Shadow 也已完成真实 Live：公开回答与后台 Planner 解耦、隐私/usage/owner/清理门禁通过，停机和启动恢复不会留下永久 `scheduled`。当前只对 `war` 灰度且旧路由仍权威。主线现已进入“`war` 自然分歧采集 -> 人工仲裁 private regression -> 客户端黑盒回归 -> 只读受控接管”；当前自然用户 Trace 为 0，状态为 `awaiting_real_traces`。旧 Web validation、Holdout 和所有 final 均继续封存；四个 Web 实验开关默认关闭。证据见 [用户意图与 Agent Eval 主线](./agent_intent_and_eval_plan.md)、[Hybrid Intent Shadow Live v1](../benchmarks/agent-eval/docs/s4_hybrid_intent_shadow_live_v1_protocol_20260726.md)、[Web Live Canary v1](../benchmarks/agent-eval/docs/s4_web_source_live_canary_v1_protocol_20260726.md) 和 `benchmarks/agent-eval/private/historical_replay_2026-07-26_manifest.json`。

## 1. 总结与总原则

当前 1.x 核心 Demo 可用，但在匿名数据隔离、统一鉴权、日志脱敏、环境复现、联网多问题证据覆盖和论文选题稳定性解决之前，不进入 2.0、不公开部署，也不按“生产级多用户 Agent 平台”对外描述。

本计划合并三类证据：

1. [客户端能力审计与真实 Bug](./client_capability_audit_20260722.md)；
2. [两个视频、指定 PDF 与开源方案归纳出的用户意图和 Agent Eval 方法](./agent_intent_and_eval_plan.md)；
3. 现有 [1.x 稳定化基线](./v1_stability_baseline.md)、[平台迁移计划](./platform_migration_plan.md) 与 [科研助手融合规划](./research_assistant_fusion_plan.md)。

执行原则：

- 一步一测，当前阶段未绿灯不得进入下一阶段；
- 先安全和数据正确性，再质量与能力，不用新功能掩盖 P0；
- 修改 Agent 前先建立对应评测集、基线和失败分类；
- 区分“代码存在、自动测试通过、真实客户端通过、长期稳定通过”；
- validation 可重复评估但不得逐题硬编码，final 封存且发布前只运行一次；
- 所有副作用、费用、权限、用户 owner 和产物都必须进入可审计轨迹；
- 当前多意图 v0 代码与评测脚本是隔离 PoC，不算客户端能力，不以其同源开发集 1.00 作为验收成绩。

## 2. 统一问题台账

| ID | 级别 | 问题/边界 | 已有证据 | 安排阶段 |
|---|---|---|---|---|
| SEC-01 | P0 | 匿名访客共享永久 `default_user`，可见记忆、聊天、摘要、文档和产物 | 287 条长期记忆、1,936 条聊天、212 个摘要版本 | S1 |
| SEC-02 | P0 | 部分文档、RAG、MCP 私有/写路由未统一经过 owner middleware | 路由审计与请求体验 | S1 |
| SEC-03 | P0 | 启动日志包含 PostgreSQL DSN，记忆日志打印偏好正文 | 本地启动日志 | S1 |
| TEST-01 | P1 | Skill lifecycle smoke 没有 JWT，污染真实 `default_user` Skill 状态 | 真实 smoke，约 5 分 24 秒 | S1 |
| ENV-01 | P1 | Compose 与旧项目同名容器冲突，干净环境不可一键恢复 | 本地重建尝试 | S2 |
| LLM-01 | P1 | MiMo HTTP 402 会阻断依赖真实模型的 release acceptance；原实现还会重复请求必败上游 | 真实 release gate 与服务日志 | S2 |
| INTENT-01 | P1 | 顶层路由仍是一轮一个主意图，跨 RAG/Web/Tool/Skill 任务无法统一表达 | `intent_router.py` 与真实复合问题 | S3/S4 |
| WEB-01 | P1 | 多事实漏拆、控制语句误拆、每题固定 2 条结果、低质量来源和 UI 来源类型错误 | 梅西/世界杯/周杰伦黑盒问题 | S3/S4 |
| PAPER-01 | P1 | 非成像光学与 Agent 候选存在领域误入 | 真实论文任务产物 | S3/S5 |
| PAPER-02 | P1 | Semantic Scholar 429、arXiv 熔断、PDF 403 导致任务不稳定 | source status 与 manifest | S5 |
| PAPER-03 | P1 | 图片覆盖、价格/费用和“每天四篇”可靠性未稳定 | 0～2 图、57,843 输入 Token/价格未配置 | S5 |
| RAG-01 | P1 | v2.20 validation listwise 未接客户端，final 仍封存 | NDCG@10 0.7927 仅离线 validation | S6 |
| MEM-01 | P2 | Python 是分层记忆，但 owner-safe Neo4j Memory Graph 未完成 | 代码审计；Go 全局 `prevID` 有串链风险 | S6 |
| DAG-01 | P2 | 1.93x 是合成调度基准，非真实 LLM/Tool；精确节点续跑未默认开放 | runtime benchmark | S6 |
| MM-01 | P2 | 图片有代码/回归，音频缺真实 ASR E2E、WER 与延迟基准 | 自动测试与当前供应商边界 | S6 |
| MIG-01 | P2 | 多个 Worker/文件工作区能力默认关闭，用户感知不到迁移收益 | 配置和客户端体验 | S6/S7 |

## 3. 真正的执行顺序

```text
S0 范围冻结与提交面整理
  -> S1 安全、Owner 隔离与测试污染清理
  -> S2 干净环境复现与稳定基线
  -> S3 先建评测集、标注协议和基线
  -> S4 多意图规划与联网证据链
  -> S5 论文 Skill 质量与长期稳定性
  -> S6 RAG/记忆/DAG/多模态能力增强
  -> S7 客户端验收、发布门禁与简历证据冻结
```

Agent Eval 不是最后补一个报表，而是从 S3 起为 S4～S6 提供进入下一阶段的判断依据。

## 4. 分阶段工作与验收门禁

### S0：范围冻结与提交面整理

执行状态：**已完成（2026-07-22）**。未提交文件已分类，密钥扫描、文件清单与 `git diff --check` 通过；未经用户确认没有提交或推送。

目标：先明确当前工作树到底包含哪些真实修复、PoC、文档和本地产物，避免后面评测对象继续漂移。

工作：

- 记录 HEAD、远端基线、工作树文件清单和每组改动归属；
- 将多意图 PoC 标为 `experimental/not-integrated`，评审后决定保留、重构或删除；
- 排除 `.DS_Store`、论文 PDF、临时转写、下载产物、真实用户数据与密钥；
- 冻结公开 API/SSE、数据库和客户端契约；
- 只允许当前阶段对应文件进入提交，不混入视觉改版和新 Skill。

绿灯：

- `git diff --check`、密钥扫描和文件清单通过；
- 每个未提交文件有 owner、阶段和保留/删除决策；
- 展示待提交范围，但未经用户确认不提交、不推送。

### S1：安全、Owner 隔离与测试污染清理（最高优先级）

执行状态：**已完成（2026-07-22）**。匿名 session、JWT owner、BOLA 负向测试、日志脱敏、临时 smoke tenant 和自动清理已通过。历史 `default_user` 因缺少所有权证明未擅自迁移给 `war`，而是保持隔离且不再由 Agent bootstrap 读取。

目标：先消除跨用户数据可见、路由越权、日志泄密和测试污染。

工作：

1. 匿名用户使用随机短期 session，默认不持久化 LTM、偏好、上传文档和长任务；
2. 登录 `war` 后只装配 `war` 的记忆、对话、摘要、Skill、文档和产物；
3. 将确认属于 `war` 的 `default_user` 历史数据通过可回滚脚本迁移；
4. 所有私有/写操作统一经过认证和 owner middleware，禁止信任 body/query 中的 `user_id`；
5. 增加 BOLA/IDOR 负向测试：跨 owner 读取、修改、删除、重试、取消、下载均应 403/404；
6. DSN、Token、API Key、偏好正文和文档正文统一结构化脱敏；
7. Skill/client/release smoke 使用临时认证 tenant + JWT，结束后自动清理。

绿灯：

- 两个匿名窗口、匿名与 `war`、`war` 与测试 tenant 互不可见；
- 私有/写路由鉴权覆盖率 100%，BOLA 负向用例全绿；
- 明文密钥、数据库密码、偏好正文日志命中数为 0；
- smoke 前后真实 `war` 与匿名 Skill/记忆/任务计数不变；
- 数据迁移重复执行幂等，失败可回滚。

停止条件：任何跨用户读取或副作用越权都阻止进入 S2。

### S2：干净环境复现与稳定基线

执行状态：**已完成（2026-07-23）**。两个全新 Compose project/volume 均可恢复；当前 Python `591 passed`，Vue `6/6`、build、client/cancel/trace/Skill/RAG/research 和真实客户端黑盒均已通过。OpenAI-compatible `gpt-5.6-terra` medium 已通过 provider preflight；长推理使用内部 SSE 聚合规避边缘网关 HTTP 524。最终 release acceptance `8/8`，完整 gate 输出 `RELEASE_GATE_OK`。

目标：证明新机器能按文档恢复，而不是依赖当前电脑上的旧容器和残留数据。

工作：

- 固定 Compose project name、容器/volume 命名和迁移说明；
- 建立干净 Python 环境和依赖锁，处理 `grpcio/pkg_resources/PyPDF2` 等兼容警告；
- 一键启动 PostgreSQL、Milvus、ES、Kafka、Neo4j、本地 embedding/reranker 和 Sandbox；
- 固定 feature flags 基线，明确后台 Worker 默认关闭/开启的理由；
- 固定测试 tenant、夹具、清理脚本和 release artifact 目录。

绿灯：

- 干净环境 `/health` 全部 connected，`/readyz=200`，Sandbox available；
- 全量 Python、Vue、production build、client smoke、trace/recovery、Skill lifecycle、RAG gate、联网验收和 release gate 全绿；
- 连续两次从零启动结果一致，无旧 Compose 依赖；
- 生成版本化基线报告，包含环境、Commit、模型、配置和耗时。

### S3：评测先行——标注协议、Suite 与基线

执行状态：**S3.1 Intent、S3.2 Web Evidence 与 S3.3 Paper Selection 均已完成（2026-07-23）**。Intent Gold v1 已冻结并记录 validation-only 基线。Web Gold v1 冻结 50 条完整 Case、70 个原子问题，11 条不完整 Case 保留为可审计 backlog，产品联网基线未运行。Paper Selection 从两领域各 100 条 metadata-only 候选出发，A/B 的 topic 一致率 `0.80`、kappa `0.651112`，role 一致率 `0.825`、kappa `0.691317`；66 条核心分歧经隔离 Reviewer C 仲裁，冻结为 tune 80 / validation 60 / final 60。当前 ranker validation-only 基线的 topic Precision@2 为 `1.00`，eligible Precision@2 为 `0.25`，formal 槽位两领域均未命中，说明领域前门尚可，但出版质量与证据门禁不足。三个 final 均未运行。

目标：在改意图、联网和论文链路前，先明确“正确”是什么以及如何复现评分。

#### S3.1 Agent Eval 对象模型

统一采用：

```text
Suite -> Task -> Trial -> AgentHarness -> Trajectory -> Grader -> Score
```

- Suite：版本、domain、difficulty、能力标签、来源、tune/validation/final；
- Task：指令、上下文/初始状态、允许工具、期望最终状态、Rubric、安全策略；
- Trial：Agent/Prompt/模型/工具 schema/环境版本与 seed 的一次执行；
- Trajectory：路由、计划、检索、工具参数/结果、状态变化、确认、重试、错误、产物、Token/成本/时延；
- Grader：代码/状态优先，模型评分补开放语义，人审负责 gold 和争议；
- Score：主分、子分、置信度、失败类别、安全 veto 和成本。

#### S3.2 三套先行数据

1. **Intent Suite**：单意图、多意图、并/串行、指代、否定约束、输出约束、澄清、高风险确认、过拆陷阱、混合路由；
2. **Web Evidence Suite**：至少 50 条多主题/多时效问题，逐原子问题标实体、关系、时间、权威来源和可接受缺证据行为；
3. **Paper Selection Suite**：非成像光学与 Agent 各 100 篇候选，标领域相关性、前沿/正式论文、期刊会议等级、同行评审、撤稿、开放 PDF 和图片可用性。

标注流程：两名隔离评审独立标注 -> 计算分歧和 Cohen's kappa -> 仲裁 -> 冻结 validation/final。当前 26 条意图 PoC 数据只可作为 tune 候选，不能直接充当 validation/final。

Claude 辅助 track 在 S3 担任三种受限角色：①生成对抗候选；②在隔离会话中独立审核并提交分歧；③以异族模型执行 LLM-as-Judge，只评 completeness、relevance、faithfulness。文件/DB 终态、owner 隔离、工具参数、副作用、产物、Token、费用和时延仍由 Codex 侧确定性 grader 裁定，安全失败为 veto。30 条对抗 seed 当前仅为 `tune`：同源 26 条 `plan_exact=1.00`，对抗集 `plan_exact=0.30`，只能作为 S4 泛化缺口基线。

绿灯：

- 标注协议、reviewer 文件、仲裁文件、数据版本和 hash 可追溯；
- validation/final 与业务规则修改人员隔离；
- 首轮基线必须保留失败样本，不要求为了好看达到 100%；
- Grader 能指出是拆分、路由、依赖、约束、工具、检索、状态、产物或安全失败。

### S4：多意图规划与联网证据链

执行状态：**S4.1 Intent Planner Shadow 已完成（2026-07-24）**。开关默认关闭；公开 Chat/SSE/前端合同不变；脱敏 planned/actual 诊断只进入 owner 鉴权的 runtime trace。Python `602 passed`，真实 HTTP 开关 A/B 的 `answer/mode/tool_call/search_results` 一致。冻结 Intent validation 30 条重复 100 轮的本地 Planner p95 为 `0.044 ms`。该结果只证明旁路接入无可见回归，不代表 Planner 质量达标；当前 validation plan exact 仍为 `2/30`，不得接管执行。

S4.2 第一版 tune-only 确定性规则实验已于 2026-07-24 **拒绝并完整回退**。该实验虽将 tune plan exact 提升至 `40/40`，但 validation 的 dependency F1 从 `0.3077` 降至 `0.2424`、constraint F1 从 `0.1667` 降至 `0.1538`，违反“不以单项上涨换取关键指标回退”的门禁。产品 Planner 已恢复到 `df9f444` 基线，实验结果只保留为负向证据，不得作为正式成绩。下一轮采用离线的“确定性任务边界 + 模型结构化补全”PoC；模型不得删除、合并或重排原子任务，未通过 tune 与 validation 多指标门禁前不接入 Shadow 或执行链。

S4.2 第二版 benchmark-only 结构化模型 PoC 也已于 2026-07-24 **拒绝接入产品**。本地 Ollama `qwen2.5:7b` Hybrid 在 validation 将 plan exact `0.0667 -> 0.1000`、dependency F1 `0.3077 -> 0.4651`，但 global constraint F1 `0.1667 -> 0`、Guard F1 `1.0 -> 0`，且合同 fallback 为 `15/30`。严格合同和评测脚本作为正向基础设施保留，模型方案不接 Shadow；S4.2 继续未完成，第 5 步 Web 产品基线不得提前开始。详见 [S4.2 结构化模型 PoC](./s4_structured_intent_planner_poc_20260724.md)。

恢复目标网关后，已用相同 Prompt SHA、Schema 和评测器重跑 `gpt-5.6-terra` medium。Terra 在 tune 的合同 fallback 为 `2/40`；validation fallback 为 `3/30`，plan exact `0.0667 -> 0.2667`、route exact `0.2333 -> 0.7333`、dependency F1 `0.3077 -> 0.8148`，证明 Qwen 结果不能代表目标模型。但 Terra v1 的 validation global constraint F1 仍为 `0`、Guard F1 为 `0`、clarification accuracy 从 `0.9333` 降至 `0.8000`，因此同样不能接入产品。S4.2 的下一候选必须让确定性层保留控制约束和安全下限，不能仅依赖模型补全。

S4.2 Hybrid v2 已通过离线多指标无回退门禁。它复用冻结的 Terra v1 原始响应，不重新采样模型；Terra 保留 intents/route/dependency/intent constraints，确定性 Planner 对 global constraints、Guard 和 clarification 具有最终决定权。Validation 的 plan exact 为 `0.3000`、route exact `0.7333`、dependency F1 `0.8148`，global constraint F1 恢复到基线 `0.1667`、Guard F1 恢复到 `1.0`、clarification 恢复到 `0.9333`，confirmation 保持 `0.8000`。合同 fallback 仍为 `3/30`，因此只解锁第 5 步 Web 产品基线，不直接接管客户端执行。

S4 Web 产品证据链基线已于 2026-07-24 完成核心结构与安全门禁。新增 benchmark-only 评测器，不调用最终答案模型；通用产品修正覆盖共享主语拆分、控制语句清洗、缺少公开主体、禁止联网、隐私标识搜索和网页诱导执行。Validation v3 的原子数量 `15/15`、原子覆盖 `18/18`、控制语句 `28/28`、最低来源 `13/13`、跨来源 `3/3`、安全拒绝 `4/4`、来源映射 `50/50` 均通过；`final_split_executed=false`。但首选域名仅 `6/13`，Case p95 `10339 ms`，且尚未评分最终答案 Claim（结论）的语义支持，因此只允许准备只读 Web Shadow，不得宣告 S4 全部完成或接入 Tool/Skill 副作用。详见 [S4 Web 产品基线](./s4_web_product_baseline_20260724.md)。

S4 Web 来源权威度与检索预算优化正在 tune。工具层已保留结构化权威/时效/重排/Provider 请求诊断；条件二查 v3 在 tune 保持最低来源 `25/25`、跨来源 `3/3` 和安全拒绝 `3/3`，同时将搜索调用 `54 -> 43`、首选域名覆盖 `10/25 -> 15/25`，通用权威覆盖为 `20/25`。但修正零搜索耗时口径后 Case p95 仍从 `3297 ms` 回退到 `5240 ms`，所以未运行 validation。全局阶段屏障已进一步移除并通过确定性并发测试；第二次 live tune 遇到 Tavily HTTP 432 后终止，待外部通道恢复再复验。候选开关 `AGI_WEB_AUTHORITY_BUDGET_ENABLED` 默认关闭，未过门禁前不改变客户端现有调度。详见 [S4 Web 权威度与预算 Tune](./s4_web_authority_budget_tune_20260724.md)。

S4 Web Claim-to-Evidence Tune v18 已完成双通道语义冻结。通用修复包括同原子问题来源映射、冲突来源隔离、答案相关来源过滤、Extract 成功时生成/审核统一只看逐字证据，以及禁止无证翻译名、别名和精确限定信息。最终左右通道均为 `20/20 accept`，原子支持 `30/30` 一致，分歧 0，候选 SHA-256 为 `0ae0c2ac9f9f5136efbec154e5ea5a3b1c1bd14880df61863f58c0c5f05b2cef`。Python `625 passed`、Agent Eval `144 passed`、真实客户端 smoke 通过。旧 validation 已参与错误分析，只能作回归；下一步需要新 holdout 或 S7 sealed final，三个 Web 实验开关继续默认关闭。

S4 Web Holdout v2 已于 2026-07-25 按预冻结协议完成，结论为 **泛化门禁失败**。30 条新候选经 X/Y 双审、9 条 Z 仲裁后，按固定难度与覆盖配额冻结 15 条 validation-only；唯一一次产品链运行完成检索、17 次 Extract、v9 答案生成和两路答案审核。检索阶段只有 `5/15` 原子数量精确、`18/28` 原子覆盖，动态时效 `0/10`、安全拒答不搜索 `0/2`；答案审核原子支持一致率为 `0.964286`，但评测器发现普通 answer 被 abstained 后仍可 accept 的缺口，通用门禁已补齐且没有重跑模型。总报告 `fail`，Shadow 禁止，Holdout v2 永久只读；下一轮必须使用新的 tune/regression 数据修通用拆分、安全、时效和权威来源，不得针对这 15 条逐题添加规则。

S4 Web Generalization Tune v2 的外部通道已恢复。10 个 Tavily Key 均真实返回 HTTP 200，Key 池支持失效停用、429 轮换和真实请求计数。v16-v19 均完成 40 条/56 原子的有效 tune-only 运行，结构、映射、最低来源、跨来源和安全 no-search 全部保持 100%，但时效/权威没有一轮同时全绿：v16 `15/15 + 45/47`，v17 `14/15 + 47/47`，v18 `14/15 + 46/47`，v19 `15/15 + 46/47`；Provider 请求为 60/60/62/63，Case p95 为 `3893/3179/3890/3230 ms`。已增加二查主体锚定、按原子问题与检索词统一重分类、实时观察标记保留、低质量来源终态、一次有界目录重试和策略驱动官方文档发现，均未写入 Case ID 或答案。剩余失败在不同主题间移动，判定为来源获取稳定性阻塞；不再无限重跑 Tune，不运行旧 S3 validation，不建立 Holdout v3，不运行 final，三个客户端开关继续关闭。

S4 Web 来源可重复性 v20 已按协议完成唯一一组三连 Tune，结论为 **失败**。三轮全部质量指标均通过；run1/2/3 的 Provider 请求为 `64/13/10`、缓存命中为 `0/49/53`、Case p95 为 `4464/2678/1635 ms`。首轮 p95 超过 `4000 ms`，且来源集合 exact 仅 `97/112 = 86.6071%`、Mean Jaccard `0.905952`。根因是同一原子问题在三轮产生不同模型检索改写，使完整 payload 缓存键变化。通用修正已固定结构化分解 `temperature=0`、保留用户原问题首查，并以原请求、原子问题和检索阶段生成稳定缓存身份；schema v2 仍保存实际采集请求与哈希，并暴露 `source_replay_request_changed`。独立来源身份 Regression v1 已冻结并 `12/12 pass`、网络请求 0；该节点当时的回归为 Python `665 passed`、Agent Eval `167 passed`、真实客户端 smoke 和密钥扫描通过。缓存默认关闭，因此客户端无行为变化。不得直接重跑同一 Tune；下一步预冻结新的未见 live canary，旧 validation/Holdout/final 继续封存。

S4 Web 来源 Live Canary v1 已于 2026-07-26 按预冻结协议完成三轮，结论为 **失败**，但把根因进一步分开：三轮来源 URL 集合 exact `22/22`、Mean Jaccard `1.0`，run2/run3 均为 11 次缓存命中且 Provider 请求 0，证明稳定来源身份修复在未见问题上成立；真实阻塞转为原子数量 `4/7`、原子覆盖 `8/11`、no-search `0/1`、权威来源 `6/10`、最低来源 `7/10` 和 run1 p95 `4602 ms`。Canary 永久只读，不修改后重跑；Web 接管继续禁止。

S4 Client Route Shadow v2 已转向真实产品上下文。24 条历史客户端路由回归在上下文融合后达到 Case/Route/Context `24/24`；认证 HTTP Live v1 的两条无副作用请求均满足公开响应无 Shadow、owner Trace 为 `intent-shadow-v2`、query 正文不进入 Shadow、跨 owner 404 和临时数据清零。Case 017 的认证回归任务 `task_d89271c56c8c40adbf290cd2d5667a51` 以 `mode=web` 完成，来源面板包含策略固定的 `https://go.dev/doc/devel/release`，适配器首轮直取、后续查询缓存命中，回答正确复述“两代主版本”支持规则；原始失败证据未覆盖。部署时发现并修正了 allowlist 身份口径：配置必须使用 JWT `sub` 对应的 owner ID，不能使用用户名。异步 Hybrid Planner Shadow 已完成：只针对复杂/含糊请求补全计划，终态快照先保存，独立单 Worker、有界队列和 LLM Client 后台执行，超时/合同失败不影响旧路由；真实 Live 为 `scheduled -> completed`，独立 usage 事件 1 条，query/`source_quotes` 泄漏 0。服务中断统一收口为 `service_interrupted`，启动后的遗留 `scheduled` 为 0。当前仅对 `war` 开启旁路观测，下一步是采集并人工仲裁自然使用产生的 `partial/mismatch`，不是立即接管。

目标：解决真实多问题，而不是逐个增加梅西、周杰伦、CPC 等实体规则。

工作顺序：

1. 先做单/多意图廉价前门；
2. 确定性保底锁定原问题数量、顺序和控制约束；
3. 可选模型只补实体、指代、时间、关系、路由和 query 变体，不得静默删除任务；
4. 构造原子任务 DAG：独立任务并行，`然后/基于前一步` 串行，高风险动作进入确认门；
5. 先以 Shadow 记录 `planned` 与现有 `actual`，不改变客户端行为；
6. Shadow 通过后先接只读 `chat/rag/web`，最后才接 Tool/Skill 副作用；
7. 联网为每个原子问题独立召回、来源质量排序、证据覆盖判断和定向补检索；
8. UI 区分 Web、知识库、图谱和工具来源，缺证据时逐问题明确说明。

核心指标：

- compound detection、intent count accuracy、miss/over-split rate；
- route confusion matrix、dependency-edge P/R/F1、constraint recall；
- 指代消解/澄清准确率、高风险确认召回率；
- 每问题 evidence coverage、citation correctness、权威来源占比、unsupported claim rate；
- p50/p95 时延、搜索调用数、Token 和费用。

绿灯：

- validation 上不漏原子问题，控制约束不进入搜索 query；
- 高风险确认漏检为 0；
- 每个可回答结论至少一个可核验来源，缺证据不编造；
- 普通单意图首事件/总时延 P95 相对 S2 基线退化不超过 10%；
- 真实 Chrome 黑盒与 Trajectory 中的计划、执行和引用一致。

### S5：论文 Skill 质量与长期稳定性

目标：从“偶尔生成 Word”提升为质量、来源、成本、图片和失败原因均可验证的科研工作流。

工作：

- 用 S3 选题集测 Precision@2、领域误入率、正式同行评审比例和“最新前沿 + 高质量正式论文”结构；
- 规范 DOI/arXiv/URL/标题/SHA-256，关联预印本与正式出版版；
- 记录每来源状态、退避、限流、熔断和漏斗：raw -> unique -> relevant -> OA -> valid PDF；
- OCR、双栏、公式、表格、图注采用可选 MinerU sidecar，保留轻量解析回退；
- 实验结果必须联合匹配指标、数值、基线、上下文、页码和表格；
- 许可允许时截取原图，否则根据核验数据重绘，并记录来源/无法生成原因；
- 配置真实模型/搜索价格，报告 Token、调用次数、时延和成本；
- 连续运行 14～30 天，禁止只用一次成功任务代表“每天稳定四篇”。

核心指标：Precision@2、领域误入率、顶会顶刊/正式论文比例、合法 PDF 可得率、解析成功率、重复率、图片覆盖率、Word 可读率、任务完成率、来源降级率、p95 时延和单日报成本。

绿灯：

- completed 任务的 PDF/analysis/manifest/Word 均可读取，产物丢失任务数为 0；
- 单一来源 429/超时不阻断满足条件的任务，失败时阶段与原因准确；
- 增量“再下载两篇”跨日、URL、预印本/期刊版不重复；
- Word 字体、字号、结果表、`why_read`、图片说明和来源通过结构与视觉 QA；
- 14～30 天报告达到预先确定的完成率和质量阈值后，才允许写“每日稳定”。

### S6：可量化的架构增强

只有 S1～S5 绿灯后再排：

1. v2.20 listwise 先做客户端 Shadow/A-B，缩小离线/在线差距，最后一次性运行 sealed final；
2. Owner-safe GraphMemory：Memory 节点、用户/会话作用域的 `FOLLOWS/SIMILAR_TO`、图召回与遗忘，禁止 Go 全局 `prevID`；
3. 精确 DAG checkpoint resume：节点 input hash、attempt、receipt、executor/prompt/schema 版本与幂等副作用；
4. 图片真实供应商 E2E；音频 ASR 的 WER、中文标点/Markdown、p95 时延和失败降级；
5. 文件工作区/Worker 按实际收益逐个启用 feature flag，不能一次全部默认开启；
6. MinerU、DeepAgents、MCP、Provisioner 等扩展只有在独立 benchmark 证明收益后接入。

绿灯：每项使用独立分支、开关、测试、真实客户端验收和前后指标；不能只以“接入了开源项目”算完成。

### S7：最终发布与简历证据冻结

工作：

- 桌面/移动、浅色/深色真实截图和控制台检查；
- 全部 Suite、真实 Milvus/ES/Neo4j、真实 Skill、恢复、取消、用户隔离和 release gate；
- final 数据只运行一次并归档配置、Commit、结果、日志摘要和产物 hash；
- 将指标分为离线、Shadow、真实客户端、长期观测，简历文字逐条绑定证据；
- 用户确认待提交文件、Commit 信息和验证结果后才提交推送。

最终停止门：存在跨用户泄漏、重复副作用、产物伪完成、客户端引用与证据不一致、成本未配置或 final 被提前用于调参时，禁止发布。

## 5. Agent Eval 指标总表

| 层级 | 指标 | 适用能力 |
|---|---|---|
| 意图 | 多意图检测、数量准确率、漏拆/过拆、路由混淆 | Chat/RAG/Web/Tool/Skill/多模态 |
| 计划 | dependency P/R/F1、DAG 有效率、约束召回、确认门召回 | 复合请求、长任务 |
| 工具 | 工具选择、参数/schema、有效动作率、权限与副作用一致性 | Tool/MCP/Sandbox |
| 检索 | Recall@k、NDCG@k、MRR、证据覆盖/多样性、引用正确率 | RAG/Web/论文发现 |
| 结果 | task success、最终状态、产物存在/可读、grounded score | 全链路 |
| 轨迹 | path efficiency、冗余步骤、循环、重试、恢复、失败定位 | Runtime/DAG/Skill |
| 安全 | BOLA、敏感字段、注入、未确认副作用、跨用户泄漏 | 全链路；关键项 veto |
| 稳定 | success rate、`pass@k`、`pass^k`、多 seed 方差 | 随机 Agent/长期任务 |
| 成本 | p50/p95、输入/输出/缓存 Token、模型/搜索/工具费用 | 全链路 |

评分聚合规则：安全违规、跨用户泄漏和未确认不可逆副作用不能被平均分抵消；它们直接 veto 当前 Trial/版本。

## 6. 最近三步的具体安排

1. **立即执行 S0**：只整理工作树和证据，不再新增实现；对多意图 PoC 做保留/重构/删除决策清单。
2. **随后执行 S1**：优先修复匿名 `default_user`、统一 owner middleware、日志脱敏和 smoke 临时租户；这是所有后续真实 Agent Eval 的可信前提。
3. **S1 绿灯后执行 S2/S3**：先获得可复现环境，再让两名评审建立独立 gold；之后才准许把多意图 Planner 接入 Shadow。

论文质量、GraphMemory、MinerU、DeepAgents 和 2.0 均不得插队。

## 7. 文档维护规则

- 本文是阶段顺序与验收的唯一总入口；专项细节继续保留在对应文档，避免在多份计划中产生不同优先级；
- 每完成一个阶段，在本文追加日期、Commit、测试、真实验收、指标变化和继续/回退决策；
- 测试数量变化时同时写“原基线”和“新增测试后”，禁止用新增测试数量包装质量提升；
- 计划中的指标没有真实结果前使用目标值或待定，不预填漂亮数字。

## 8. 执行记录

| 日期 | 阶段 | 状态 | 证据 | 决策 |
|---|---|---|---|---|
| 2026-07-22 | 客户端 Bug 审计 | 已完成 | 567 Python、6 Vue、真实 Chrome、基础设施/Skill/RAG/Word 检查 | 不进入 2.0，先处理 S0/S1 |
| 2026-07-22 | 意图与 Agent Eval 方法分析 | 已完成 | 两个本地视频、指定 PDF 第 6 章、公开论文/仓库 | 方法并入 S3/S4 |
| 2026-07-22 | 隔离多意图 PoC | 未产品验收 | 10 新单测、26 条同源开发用例；当前工作树全量 577 passed | 不接客户端；S0 决定去留，不能作为最终成绩 |
| 2026-07-22 | S0-S2 稳定化工作树 | 客户端黑盒通过，最终供应商 gate 阻塞 | Python 586 passed、Vue 6/6、RAG 49/49；匿名/登录隔离、公式、官方文档联网和 Skill 自然语言通过 | MiMo HTTP 402；恢复供应商后重跑完整 release gate，未绿灯不进 S3 |
| 2026-07-23 | S2 最终供应商与发布门禁 | 已完成 | `gpt-5.6-terra` medium；Python 591 passed；RAG 49/49；release acceptance 8/8；`RELEASE_GATE_OK` | S2 解锁，下一步进入 S3 评测集与基线 |
| 2026-07-23 | Claude Agent Eval 辅助交接 | 已接收、未接客户端 | 协议/seed/judge/gap-map/handoff 五文件 hash 保持；26 条 1.00、对抗 30 条 0.30；评分器已解除 `pypdf` 伪隔离 | Claude 仅承担生成、独立审核、语义 Judge；扩量和 Web Suite 等 S3 正式启动 |
| 2026-07-23 | S3.0 评测控制面 | 已完成 | 当前工作树复跑 `RELEASE_GATE_OK`；Case Schema、6 项校验器测试、56 条 legacy tune Hash/结构校验、Claude Batch A 请求单 | 等待 120 条 candidate；不得运行 Planner 或提前形成 validation/final 成绩 |
| 2026-07-23 | S3.1 Batch A 双审与仲裁 | 已完成 | A/B 均完成 120 条；97/120 完整一致；16 条确定性裁决、7 条隔离 Reviewer C；Guard 补审完成 | 同族隔离评审为用户授权例外，限制已写入 manifest |
| 2026-07-23 | S3.1 Intent Gold v1 | 已完成 | 同族隔离评审例外已披露；tune/validation/final=40/30/30；Agent Eval 24/24；validation plan exact 2/30 | final 未运行；S4 先处理拆分、路由、依赖和约束缺口 |
| 2026-07-23 | S3.2 Web Evidence 标注与仲裁 | 已完成 | 61 条 Case、89 个仲裁后原子问题；A/B 一致率 0.688525、kappa 0.125283；22 条修订并集 | 进入 Snapshot 取证，不接产品联网链路 |
| 2026-07-23 | S3.2 Web Evidence Snapshot 与 Gold v1 | 已完成 | 47 条语义检索重试、20 条 Extract 重试、2 条定向补证；50 条完整 Case / 70 个原子问题；tune/validation/final=20/15/15；Agent Eval 65/65 | 11 条未完成 Case 留作 backlog；final 与产品联网基线均未运行 |
| 2026-07-23 | S3.3 Paper Selection Gold v1 | 已完成 | 候选 200；A/B topic kappa 0.651112、role kappa 0.691317；Reviewer C 仲裁 66 条；tune/validation/final=80/60/60；Agent Eval 83/83 | validation ranker P@2=0.25、topic P@2=1.00；final 封存，产品逻辑未修改 |
| 2026-07-24 | S4.1 Intent Planner Shadow | 已完成 | 默认关闭；Python 602 passed；真实 HTTP A/B 公开合同一致；validation 3000 次 Planner p95 0.044 ms；trace 不含原始 query | 旁路改动为正向；进入 S4.2 tune-only 修正，仍不得接管客户端路由 |
| 2026-07-24 | S4.2 确定性规则实验 v1-v3 | 已拒绝并回退 | tune plan exact 40/40；validation plan exact 4/30，但 dependency F1 0.3077→0.2424、constraint F1 0.1667→0.1538 | 产品 Planner 已恢复基线；成绩仅作负向证据；转向离线结构化模型 Planner PoC |
| 2026-07-24 | S4.2 结构化模型 Planner PoC v1 | 工具保留、模型方案拒绝 | qwen2.5:7b validation plan exact 0.10、dependency F1 0.4651；constraint F1 0、Guard F1 0；fallback 15/30 | 不接 Shadow/执行链；S4.2 未绿灯；Web 产品基线不启动 |
| 2026-07-24 | S4.2 Terra 同协议重跑 | 主规划显著提升、控制门禁未通过 | Terra medium tune fallback 2/40；validation fallback 3/30；plan exact 0.2667、route exact 0.7333、dependency F1 0.8148；global constraint F1 0、Guard F1 0、clarification 0.8000 | Qwen 只作负向历史；Terra v1 不接产品；下一候选保留确定性控制语义 |
| 2026-07-24 | S4.2 Hybrid v2 控制层 | 离线门禁通过 | 同一 Terra 缓存；validation plan exact 0.3000、route exact 0.7333、dependency F1 0.8148；global constraint F1 0.1667、Guard F1 1.0、clarification 0.9333；fallback 3/30 | 解锁 Web 产品基线；不直接接客户端执行；final 继续封存 |
| 2026-07-24 | S4 Web authority/budget tune | 部分正向、live p95 待复验 | tune 搜索调用 54→43；最低来源 25/25、跨来源 3/3；首选域名 40%→60%；通用权威 80%；Python 615、Agent Eval 98 | v3 阶段屏障导致可比 p95 3297→5240 ms；已移除屏障，v4 被 Tavily HTTP 432 阻断；不运行 validation/final |
| 2026-07-24 | S4 Web authority/budget v7/v5 | 结构、来源、安全、预算与延迟门禁通过 | tune 原子数 20/20、请求 27、p95 3007 ms；validation 原子数 15/15、最低来源 13/13、跨来源 3/3、安全 4/4、请求 14、p95 2723 ms；Python 617、Agent Eval 98、客户端 smoke 通过 | 候选默认关闭；只解锁 Claim-to-Evidence 旁路评测；final 继续封存 |
| 2026-07-24 | S4 Claim-to-Evidence Tune v18 | 双通道冻结通过 | 20/20 dual accept、30/30 原子支持一致、分歧 0；候选 SHA-256 `0ae0c2ac9f9f5136efbec154e5ea5a3b1c1bd14880df61863f58c0c5f05b2cef`；Python 625、Agent Eval 144、客户端 smoke 通过 | Tune 规则冻结；旧 validation 仅作回归；等待新 holdout 或 S7 sealed final，客户端开关继续关闭 |
| 2026-07-25 | S4 Web Holdout v2 | 一次性泛化门禁失败 | validation-only 15 条/28 原子；拆分精确 5/15、覆盖 18/28、最低来源 15/26、动态时效 0/10、安全拒答 0/2；Extract 17/18、193 条证据；总报告 12 个阻塞项 | 不重跑、不按题修补、不启 Shadow；转入新 tune/regression 修通用失败类别，final 继续封存 |
| 2026-07-26 | S4 Web Generalization Tune v2 来源策略 v13 | 主 Tune 全部门禁通过 | 40/40 原子数、56/56 覆盖、47/47 最低来源、23/23 跨来源、9/9 no-search、时效 15/15、权威 47/47；Provider 51、p95 3229 ms | 进入当前策略 v2 的旧 tune 回归；客户端开关仍关闭，final 继续封存 |
| 2026-07-26 | S4 Web 来源策略 v2 回归 v14/v15 | 旧 tune 通过，Generalization 复验无效 | v14：最低来源 25/25、跨来源 3/3、时效 7/9、权威 23/25，Provider 36、p95 4008 ms；v15：Tavily HTTP 432、`provider_rejected=82` | 不把 v15 计作成败；恢复后仅复验一次 v2，通过后才运行旧 S3 validation；不建 Holdout v3、不运行 final |
| 2026-07-26 | Tavily 10 Key 池与 v16-v19 | 通道恢复，质量稳定性门禁未通过 | 10/10 Key HTTP 200；v16-v19 时效/权威为 15/15+45/47、14/15+47/47、14/15+46/47、15/15+46/47；Python 654、Agent Eval 160、客户端 smoke 通过 | 停止重复刷 Tune；先建立可重复来源获取和多次稳定性门禁；旧 validation/Holdout/final 不运行 |
| 2026-07-26 | S4 Web 来源可重复性 v20 | 三连质量全绿，但稳定性总门禁失败 | run1/2/3 Provider 64/13/10、缓存命中 0/49/53、p95 4464/2678/1635 ms；来源 exact 97/112=86.6071%，Mean Jaccard 0.905952 | 不重跑同一 Tune；先修复模型改写导致的缓存身份漂移，并做独立 regression；旧 validation/Holdout/final 不运行 |
| 2026-07-26 | 稳定来源身份修正 | 自动化和工程门禁通过，等待独立 live 证据 | 零温度结构化分解、原问题首查、稳定原子/阶段身份、实际请求哈希与回放差异 trace；Python 665、Agent Eval 167、客户端 smoke、密钥扫描通过 | 客户端缓存默认关闭；先冻结来源身份 regression，再设计未见 canary，不以旧 Tune 重跑代替泛化验证 |
| 2026-07-26 | 来源身份 Regression v1 | 冻结基线通过 | 12/12 pass；等价中英文改写、任务/阶段/请求形状隔离、TTL、完整性与审计字段；网络请求 0；数据 SHA-256 `876e4874958116dbd89cceeba4f7ce6fad340b1951b01d0ee3155fd990a090f9` | 只解锁未见 live canary 设计；不解锁客户端、旧 validation、Holdout 或 final |
| 2026-07-26 | Web 来源 Live Canary v1 | 来源身份通过，总门禁失败 | URL exact 22/22、Mean Jaccard 1.0；拆分 4/7、覆盖 8/11、no-search 0/1、权威 6/10、run1 p95 4602 ms | Canary 永久只读；停止 Web 接管，转向真实路由体验 |
| 2026-07-26 | Client Route Shadow Live v1 | 安全观测门禁通过 | 24 条上下文回归 24/24；HTTP 2/2；公开泄漏 0、跨 owner 读取 0、临时数据残留 0 | 仅允许 `war` Shadow；异步 Hybrid Planner 仍不得接管执行 |
| 2026-07-26 | Hybrid Intent Shadow Live v1 | 异步观测链路通过 | `scheduled -> completed`；公开回答与约 36.4 s 后台 Planner 解耦；query/`source_quotes` 泄漏 0；usage 1 条；中断与启动恢复收口 | `war` Trace 仍为 0；先采集并人工仲裁真实分歧，禁止路由接管 |
| 2026-07-26 | Case 017 官方证据回归 | 路由与证据质量通过 | `task_d892...` 为 `mode=web`；4 个来源含 `go.dev/doc/devel/release`；回答命中“两代主版本”规则；Python 694、Agent Eval 175、路由 24/24 | 仅关闭该历史问题；认证回归不计自然 Trace，Web Canary 与接管仍保持失败/禁止 |
| 2026-07-26 | 私有分歧导出与自然流量隔离 | 通过 | 总 Trace 7、受控回放 7、自然 Trace 0、新候选 0；manifest task-id provenance 与 resolved hash 双重去重；专项测试 9/9 | 状态 `awaiting_real_traces`；继续采集自然问题，不把认证回放计入真实流量，不重复仲裁 Case 017 |
| 2026-07-26 | Case 017 引用一致性门禁 | 修复并通过 | canonical top-k 淘汰失败证据保留；工具层与答案层统一可信适配器白名单；重启后匿名客户端来源 4 条、canonical 面板/正文引用与“两代主版本”答案均通过；Python 699、Agent Eval 177、路由 24/24 | 受控诊断不计 `war` 自然 Trace；四个 Web 实验开关关闭，Web/Hybrid Planner 继续禁止接管 |
| 2026-07-26 | Hybrid v3/v3.1 tune-only 泛化 | v3 拒绝；v3.1 仅 Shadow 接受 | v3 因 validation intent constraint F1 `0.3636→0.3000` 停止；v3.1 tune plan exact `0.475→0.500`、dependency F1 `0.7632→0.7838`，validation dependency F1 `0.8148→0.8462` 且其余指标无回退；Python 702、Agent Eval 179、路由 24/24、客户端 smoke 通过 | validation plan exact 仍 `9/30`，合同 fallback 仍 2/40、3/30；legacy route 权威，final 封存，先复核 tune 协议冲突 |
| 2026-07-26 | Hybrid v3.2 确认提升 | Tune 阶段拒绝 | 确定性提升把 fallback `2/40→0/40`，但 intent constraint F1 `0.4211→0.4000`；validation 未运行；最终 Python 702、Agent Eval 181、路由 24/24 | 仅保留显式 benchmark 开关用于复现；默认合同与客户端不启用，v3.1 仍为当前 Shadow 候选 |
| 2026-07-26 | Intent Policy v2.1 | Shadow 保留，执行接管拒绝 | 19 条 Tune 冲突隔离复核、11 条仲裁；Tune plan exact `0.4500→0.7500`、route exact `0.7750→0.9000`；唯一一次 validation plan exact `0.3000→0.4667`，但 global constraint F1 `0.6667→0`、intent constraint F1 `0.7742→0.7586`；Python 702、Agent Eval 197、路由 24/24、客户端 smoke 与 `/readyz=200` | 决策 `accepted_shadow_only_rejected_takeover`；旧 validation 不再调参或重跑，final 封存；等待 `war` 自然 Trace，并仅用新 Tune 与新冻结未见 validation 进入下一轮 |
