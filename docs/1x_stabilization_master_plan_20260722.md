# AGI-Saber 1.x 稳定化、用户意图与 Agent 评测总计划

日期：2026-07-22
适用分支：`stabilize/1.x-retrieval-skill`
状态：执行中。S0、S1、S2 已完成并通过门禁；S3.1 Intent Suite 已完成双审、仲裁、冻结和 validation 基线。用户授权全新 projectless Codex 任务代行不可用的 Claude Reviewer C，同族模型限制已披露。Intent Gold v1 为 tune 40 / validation 30 / final 30，validation Planner v0 基线 plan exact `2/30`，final 未运行并继续封存。S3.2 Web Evidence Suite 与 S3.3 Paper Selection Suite 尚未开始。证据见 [S0 工作树清单](./s0_worktree_inventory_20260722.md)、[S2 可复现环境基线](./s2_reproducibility_baseline_20260722.md) 与 [S3 执行协议](../benchmarks/agent-eval/docs/s3_execution_protocol_20260723.md)。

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

执行状态：**S3.1 Intent Suite 已完成（2026-07-23）**。`candidate -> 双审 -> 仲裁 -> 分层冻结` 生命周期、Case/Review/Guard Schema、校验器和 Grader v1 已建立。Gold v1 已冻结，validation-only 基线已记录；现有 26 条同源与 30 条对抗数据仍只属于 legacy tune，Planner 未接产品主链。S3.2/S3.3 待开始。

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
