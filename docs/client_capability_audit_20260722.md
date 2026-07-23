# AGI-Saber 1.x 客户端能力审计与稳定化路线图

审计日期：2026-07-22
分支：`stabilize/1.x-retrieval-skill`
口径：严格区分代码存在、自动测试通过、真实客户端观察和规划中能力。

本文已归档 2026-07-22 客户端真实测试与 Bug 审计原文的核心事实。原始审计只读测试时的 Python 基线为 `567 passed`；随后工作树增加了 10 条隔离的多意图 PoC 单测，完整回归变为 `577 passed`；完成 S0-S2 修复后曾为 `586 passed`，2026-07-23 完成供应商接入、长推理与上下文主题回归后为 `591 passed`。这些属于不同时间点，不得混为同一次审计结果。统一实施顺序见 [1x_stabilization_master_plan_20260722.md](./1x_stabilization_master_plan_20260722.md)。

## 1. 总体判断

当前 1.x 的核心 Demo 已可用，但尚不适合进入 2.0、公开部署或直接表述为生产级多用户 Agent 平台。以下完成度属于工程评估，不是 Benchmark 指标：

- 本地个人 Demo：约 85%。
- 稳定的单用户科研工具：约 65%-70%。
- 可公开部署的多用户平台：约 45%。

## 2. 本轮验证结果

| 能力 | 验证结果 |
| --- | --- |
| 基础设施 | PostgreSQL、Milvus、Elasticsearch、Kafka、Neo4j、Sandbox 可连接，`/readyz=200` |
| Python 测试 | 原始审计 567 passed；隔离 PoC 后 577 passed；S0-S2 初步修复后 586 passed；最终 591 passed |
| Vue | 6/6 测试通过，production build 通过 |
| 客户端门禁 | client smoke、trace/recovery smoke 通过 |
| Skill 生命周期 | 通过，但耗时约 5 分 24 秒，并发现会污染匿名默认用户 |
| RAG | CPC 定义、用途和聚光比公式能正确召回 |
| 公式渲染 | KaTeX 块级和行内公式正常 |
| 论文 Skill | 自然语言“使用论文下载 skill”可以命中，不要求 `$paper-daily-digest` |
| Word 格式 | XML 中存在黑体一号、黑体四号、宋体小四、Times New Roman 小四 |
| 论文图片 | 部分日报包含 1-2 张图片，但不能保证每篇都有图 |
| 浏览器控制台 | 未发现 JavaScript error/warning |
| Git 检查 | `git diff --check` 通过，已跟踪文件未扫描出密钥 |

## 3. 能力与真实边界

### 3.1 Hybrid RAG

已实现 Milvus Dense、Elasticsearch BM25、Neo4j GraphRAG、RRF、重排、查询改写及父子块/邻居扩展。当前可复现语料为 1,500 篇文档、18,307 chunks。

- 旧 v2 Dense NDCG@10：0.4295。
- v2.19 Dense NDCG@10：0.7246，Recall@10：0.6480，Hit@10：0.9800。
- v2.20 validation 30 条 listwise：NDCG@10 0.7927、Recall@10 0.8417、Hit@10 0.9667。

边界：0.7927 是 validation，不是 final；封存的 final 30 条尚未运行；listwise 也尚未接入当前客户端。因此不能把该分数写成线上客户端结果。

### 3.2 分层记忆

Python 版目前具备四类上下文能力：

1. 短期对话记忆。
2. 持久化滚动摘要。
3. 用户长期事实和偏好。
4. Task/Tool/Checkpoint 运行状态记忆。

边界：Neo4j 当前主要服务文档 GraphRAG，尚未完成 owner-safe 的 Memory Graph、`FOLLOWS`/`SIMILAR_TO` 关系和图扩散记忆召回。Go 版本也不能直接照搬，其全局 `prevID` 设计可能把不同用户的记忆串联。

### 3.3 DAG / Runtime

已经实现 TaskGraph、并行节点、取消、快照、恢复和后台任务迁移。当前可信的约 1.93x 提速来自合成延迟基准，不是真实 LLM/Tool 生产链路 P50/P95。精确图节点续跑仍有开关未默认启用，多 Agent 也主要是固定 research -> writer -> review，而非任意动态 Agent/Tool DAG。

### 3.4 论文 Skill

已经具备自然语言意图命中、双领域检索、去重、开放 PDF 下载、全文分析、Word 日报、失败终态、中间产物保留、`why_read`、原图合规截取或核验数据重绘，以及 dry-run/后台任务/增量下载。

边界与已观察问题：

- 非成像光学候选仍可能混入成像系统或只局部使用 CPC 的其他领域论文。
- Agent 候选容易偏向医学影像、临床决策等应用论文。
- Semantic Scholar 多次 429，arXiv 偶尔熔断，部分出版商 PDF 返回 403。
- 某次完整 2 篇任务记录 57,843 输入 Token，但价格未配置；费用 0 代表未配置而非免费。
- Word 图片覆盖不稳定；缺图时会记录许可证或证据不足原因。
- 缺少合法 PDF 时任务会正确标为 `failed`，不会伪装 `completed`。

### 3.5 多模态

图片上传、图片理解和多模态上下文回放已有代码与自动回归；当前轮次没有重新完成真实供应商图片 E2E。音频链路有自动测试和接口设计，但还缺稳定的真实 ASR 供应商 E2E、WER 与延迟基准。因此简历当前只能分别写成“图片能力已观察验证”和“音频能力处于集成验证阶段”。

## 4. S0-S2 修复复核（2026-07-22）

原审计的 P0-1～P0-3、P1-2 和 P1-3 已完成工程修复：匿名改为不持久化 session；JWT owner 覆盖私有/写路由；BOLA 负向测试通过；日志脱敏；smoke 使用临时 tenant 并清理；Compose project/volume 隔离且两次从零恢复一致。历史 `default_user` 因无可靠归属证据保持隔离，没有擅自并给 `war`。

真实匿名窗口与 Chrome `war` 窗口复核通过，控制台 warning/error 均为 0。本轮额外发现并修复：匿名 Store 私有请求泄漏、snapshots 401 被包装为 500、孤立 `$` 导致 KaTeX 退化、官方技术文档 query 覆盖不足，以及 MiMo 402 时重复请求上游。

该阻塞已于 2026-07-23 通过接入经过预检的 OpenAI-compatible `gpt-5.6-terra`（medium）解除。内部 SSE 聚合解决了长推理 HTTP 524；最终 release acceptance `8/8`，完整 gate 输出 `RELEASE_GATE_OK`。

## 5. 原始高影响问题（历史审计；当前状态以上述复核为准）

### P0-1 匿名用户共享永久 `default_user`

真实未登录客户端能访问 `default_user` 中的长期记忆、聊天、摘要、上传文档和产物。本轮读取到 287 条长期记忆、1,936 条聊天记录和 212 个摘要版本。所有匿名访客与部分无 token 测试持续向同一空间写入，既造成隐私泄漏，也导致摘要几乎每轮再次压缩。

目标行为：登录后只访问账号 owner；未登录使用随机临时 session；匿名默认不持久化长期记忆、文档和任务；将属于 `war` 的历史数据迁移到 `war`。

### P0-2 私有/写操作 API 缺少统一 owner middleware

文档写入、部分 RAG query、MCP 等路由没有全部经过统一鉴权。纯 localhost 下暴露面较小，但一旦监听局域网或公网，即存在越权访问风险。

### P0-3 日志包含敏感信息

启动日志会输出完整 PostgreSQL DSN，记忆日志会打印偏好正文。必须使用结构化字段脱敏器和日志安全回归，不应逐条手工删除。

### P1-1 联网多问题拆解与证据覆盖不足

真实复合问题中曾出现：多个事实未完全拆开、控制指令被当成检索问题、每项只取 2 个结果、低质量来源进入上下文、Web 来源在 UI 中被标成知识检索。需要使用结构化原子意图、依赖关系、每问题证据覆盖和缺证据重试，而不是继续增加实体关键词规则。

### P1-2 Skill smoke 干扰真实状态

Skill 生命周期脚本传入 query/body `user_id` 但没有 token，后端将其解析为 `default_user`，导致 smoke 会临时安装、停用或卸载真实匿名用户 Skill。测试应使用临时已认证 owner，并在结束后清理数据。

### P1-3 环境恢复不可完全复现

当前仓库执行 `docker compose up` 会与旧 Compose 项目的同名容器冲突。现有服务可以使用，但干净机器的一键恢复链路尚未成立。

### P2 迁移能力默认关闭与数据污染

文件工作区、文档 Worker、论文 Worker、Sandbox Worker 等开关默认关闭，用户难以直接感知迁移收益。大量 smoke/release 用户和对话长期留在数据库，也缺少统一测试租户清理策略。

## 6. 推荐实施顺序

### 阶段 A：安全、隔离与复现

- 匿名临时 session 与 `war` 数据迁移。
- 私有/写操作路由统一 owner middleware 与 BOLA 负向测试。
- 日志密钥、DSN、偏好与文档正文脱敏。
- Smoke 使用临时 JWT tenant 并自动清理。
- Compose 项目命名、容器迁移和干净环境启动门禁。

### 阶段 B：联网和论文质量

- 建立不少于 50 条多问题联网黑盒集。
- 原子事实拆分、控制约束识别、每问题来源覆盖、权威来源偏好和自适应重试。
- 建立非成像光学/Agent 各 100 篇候选标注集，测 Precision@2、领域误入率、正式论文比例和开放 PDF 可得率。
- 运行 14-30 天定时可靠性观测，记录完成率、重复率、来源降级、图片覆盖和真实费用。
- MinerU 作为可选 sidecar，建立双栏、扫描、公式、表格和图片解析基准。

### 阶段 C：可量化的 Agent 工程能力

- Owner-safe GraphMemory，并测跨会话记忆 Recall 与跨用户泄漏率。
- v2.20 listwise 先 shadow/A-B，再一次性运行 sealed final。
- 精确 DAG checkpoint resume，测恢复成功率、重复节点数、P50/P95 和成本。
- 建立用户意图拆分与 Agent 全链路评测，覆盖规划、工具、检索、状态变化、部分失败、安全与最终交付。
- 图片和音频分别建立真实 E2E 指标，不以自动单测替代供应商验收。

## 6. 简历证据边界

当前可以写 Hybrid RAG 离线 Benchmark、认证用户分层记忆、TaskGraph 并行/取消/快照、Sandbox 安全分级，以及论文 Skill 的真实 PDF/Word 产物。

暂不能写成既成事实：Neo4j 图谱记忆完整迁移、客户端达到 v2.20 validation 分数、真实 Agent DAG 提速 1.93x、每日稳定获得四篇顶刊论文、生产级多用户隔离完成。
