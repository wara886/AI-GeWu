# AGI-saber 科研助手融合规划：三方对比与吸收要点

> 2026-07-21。对比对象：
> - **AGI-saber**（自己的）：`/Users/yuan_dian/AI_project/AGI-saber-agent-platform`
> - **Yuxi 语析**（竞品，xerrors）：`/Users/yuan_dian/AI_project/Yuxi`
> - **Sea-Mult-Agent / ScholarAgent**（朋友的科研执行平台）：`/Users/yuan_dian/AI_project/Sea-mult-agent`
>
> 目标：把后两者的优点吸收进 AGI-saber，使其从"学习与科研智能助手"升级为**能真正跑通"读论文 → 找代码 → 建环境 → 跑实验 → 核对结论"闭环的科研助手**。
>
> **核心产品原则**：真正的科研助手不是保证每篇论文都能完整复现，而是能可靠区分并如实标记"只跑了 smoke（L0）""运行了仓库原生入口（L1）""重算了论文指标（L2）""验证了论文主要结论（L3）"。所有实验输出必须携带复现等级标记。
>
> 修订记录：2026-07-21 v2，按"代码实现 / 测试 / 设计文档 / 聊天宣称"四层证据核验后修正——Sea 定位降为编排原型、S6 标记为未落地设计、Y2 改为增强而非补缺、Y6 改为扩展现有 PG 队列、验收改为 L0-L3 分级、证据契约提前到 P0。

---

## 一、三方定位一句话

| 项目 | 一句话定位 | 技术栈 | 核心强项 |
| --- | --- | --- | --- |
| AGI-saber | 个人学习/科研智能助手（知识层强） | Python + FastAPI + 自研编排 | 混合 RAG、记忆系统、可恢复运行时、Skill 机制、安全沙箱 |
| Yuxi | 多租户企业知识库 + 智能体开发平台（工程化强） | FastAPI + LangGraph + ARQ + Vue3 | 文档解析矩阵、知识图谱、沙箱编排(provisioner)、评估体系、多租户 |
| Sea-Mult-Agent | **论文复现实验编排原型**（实验编排层强，当前验证到受控 smoke 级） | Go + Gin + Eino + React | 科研 DAG 规划、Artifact 契约、仓库发现、ReAct 依赖修复、实验可审计 |

**互补关系非常清晰**：AGI-saber 是知识与可信运行底座（检索、记忆、快照、PG 队列、安全沙箱），Sea 是三者中唯一的实验执行编排链（但其已验证边界是"真实找仓库→建环境→生成受控脚本→跑 smoke→收集产物"，尚未运行仓库原生训练入口，更未复现论文指标——见其[实验边界自述](../../Sea-mult-agent/scholar-agent/docs/experiments/2026-07-17_attention_project_native_ablation.md)），Yuxi 是平台工程参考（解析、评估、沙箱编排、租户）。融合方向 = 保留自己的知识层底座，引入 Sea 的实验编排链并把它做到 L1/L2 级，用 Yuxi 的工程化方案加固。

## 二、关键维度对比

| 维度 | AGI-saber（现状） | Sea-Mult-Agent | Yuxi |
| --- | --- | --- | --- |
| 任务规划 | 意图路由 + TaskGraph（ReAct/子 Agent 共用，受限并行） | **Planner 生成带 Artifact 契约的 DAG**，模板兜底 + LLM 规划 | LangGraph 图编排，DeepAgents 深度智能体 |
| 科研实验执行 | ✗（沙箱只是受限命令工具） | **✓ 论文解析→仓库发现→环境准备→依赖安装→实验→声明对比编排链**（受控 smoke 级：跑的是生成脚本，非仓库原生训练入口） | 沙箱内代码执行，但无实验主链 |
| 代码仓库发现 | ✗ | **✓ HuggingFace Papers API / PwC + GitHub 兜底，产出结构化验证报告** | ✗ |
| 依赖安装自愈 | ✗ | **✓ ReAct 决策(受限动作) + 规则兜底 + 3 轮上限** | ✗ |
| 沙箱形态 | 单次执行，安全加固好（网络隔离/只读根FS/cap drop） | 独立沙箱服务，**持久工作区 + runtime_session 复用 + 产物回传 + GPU 透传** | **provisioner 抽象（docker/k8s 可切换）+ 每线程沙箱 + 独立网络 + idle 回收** |
| 断点恢复 | ✓ 任务快照/replay/resume/replan + PostgresRunQueue（lease/heartbeat/cancel） | 单节点重跑仅有设计文档，代码未落地（`/api/execute` 无 `plan_id/node_id`）；Plan Store 在内存 | LangGraph checkpoint（Postgres） |
| RAG | **✓ 三路混合检索 + RRF + rerank + 答案准入（三者最强）** | ✗ | ✓ Milvus + 知识库内知识图谱 |
| 文档解析 | 仅 PDF/MD/文本，无 OCR | PDF 阅读器（前端） | **✓ MinerU/PaddleX/RapidOCR/DeepSeek OCR 等 7 种引擎可切换，表格/扫描件/版面分析** |
| 知识图谱 | ✓ 上传文档自动抽取实体关系入 Neo4j（`rag/kg.py`）+ 图召回 | ✗ | ✓ 自研 Milvus 图谱构建链路 + 图谱生命周期管理 + 图谱推理 |
| 记忆 | **✓ STM/摘要/LTM/偏好 + 生命周期管理（三者最强）** | Redis 会话记忆（可选） | 会话级 |
| 评估体系 | 无系统化 agent eval | 意图识别 benchmark、实验验收脚本 | **✓ Langfuse dataset experiment 端到端评估 + 知识库评估分离 + CLI** |
| 前端工作台 | 单页客户端 + Vue 渐进迁移 | **✓ 对话+PDF 阅读+DAG 看板+节点日志/代码/图表多视图** | ChatGPT 式对话 + 管理后台 |
| 多租户/权限 | JWT + 用户隔离（单机） | 演示级 | **✓ 管理员/用户角色、页面权限、多租户** |
| 异步执行 | SSE + 线程隔离 | goroutine + SSE 事件总线 | **✓ ARQ worker 独立进程，事件走 Redis** |
| 安全底线 | **✓ 最好**（sandbox 无 socket 挂载） | 弱（挂 docker.sock，无认证） | 中（provisioner 持 socket，沙箱本身网络隔离 + token 代理） |

## 三、从 Sea-Mult-Agent 吸收的点（实验执行层）

朋友的仓库里**已落地、可直接参考代码**的（S6 除外，见其标注）：

### S1. 科研实验执行主链（最核心的差异化能力）⭐

`解析论文 → 检索仓库 → 准备工作区 → 解析依赖 → 准备运行时 → 安装依赖 → 执行实验 → 对比论文声明`。这是 AGI-saber 目前完全没有、也是"真正的科研助手"和"能聊科研的助手"的分水岭。
**边界**：Sea 已验证的是编排链本身（8/8 节点、15 产物、61 事件可审计），实验节点跑的是它生成的受控 smoke 脚本，不是仓库原生训练入口——吸收时要以"把这条链做到 L1（原生入口）/L2（重算指标）"为目标，而不是照搬其 L0 现状。
参考：`scholar-agent/backend/internal/planner/planner.go`（模板规划）、`agent_planner.go`（LLM 规划 + 节点契约约束）、`scheduler/`（依赖解析、Ready 队列、repo_prepare/repo_discovery/reproduction_mode）。

### S2. 带 Artifact 契约的 DAG 节点 ⭐

每个节点声明 `RequiredArtifacts` / `OutputArtifacts`（如 `parsed_paper`、`repo_url`、`runtime_session`、`prepared_runtime`、`evaluation_report`），调度按契约传递产物、校验缺参。这比"上一步输出拼进下一步 prompt"的松散传递可靠得多，也是断点重跑的基础。AGI-saber 的 TaskGraph 可以直接扩展出这层契约。

### S3. 仓库发现作为"真实联网查询节点"而非 LLM 生成

`repo_discovery` 不走 LLM 文本生成，而是后端直接查 HuggingFace Papers API（Papers with Code 语义），GitHub Search 兜底，产出结构化 `candidate_repositories` + `repo_validation_report` + `repo_url`——可复现、可解释、不会幻觉出不存在的仓库。
参考：`scheduler/repo_discovery.go`、`docs/papers_with_code/01_repo_discovery_papers_with_code.md`。

### S4. 依赖安装的 ReAct 自愈（受限动作 + 规则兜底）⭐

pip 失败后把依赖列表 + 错误日志喂给模型，模型只能输出五种受限动作之一（`remove_package` / `replace_package` / `upgrade_python`(只允许切预定义镜像) / `rewrite_dependencies` / `abort`），模型无效再走规则兜底，最多 3 轮。"模型决策 + 规则兜底 + 动作白名单"这个模式对任何环境自愈场景都值得复用。
参考：`agent/coder.go` 的 `planDependencyRecovery()` / `applyDependencyRecoveryPlan()`、`docs/plan/2026-04-23_dependency_install_react_retry.md`。

### S5. 沙箱从"命令工具"升级为"持久实验工作区"

独立沙箱服务提供：持久工作区、`runtime_session` 跨节点复用（避免每步重建环境）、文件/产物回传、GPU 透传（`SANDBOX_DOCKER_GPUS=all`）。AGI-saber 沙箱安全性更好但只支持单次执行，要跑实验必须补会话化工作区。
参考：`scholar-agent/docker-sandbox/`。

### S6. plan-aware 单节点重跑（⚠️ 仅设计文档，代码未落地）

设计：`/api/execute` 携带 `plan_id/node_id`，从 Plan Store 回放上游 artifacts 作为输入，执行后把产物写回形成节点快照。
**核验结论**：仓库当前代码不含此改动——`routes.go` 中 `task_description` 仍为必填、无 `plan_id/node_id` 字段（设计文档里的文件链接指向作者本机路径，改动未推送）。因此这条只能作为设计思路吸收，在 AGI-saber 自己的 snapshot/resume + Artifact 契约（S2）之上实现"幂等节点重跑"，不存在可搬运的现成实现。
参考（仅设计）：`docs/plan/2026-04-23_breakpoint_resume_node_snapshot.md`。

### S7. 研究工作台前端形态

对话 + PDF 阅读器 + DAG 执行看板 + 节点面板（描述/实时日志/生成代码/报告/指标/图表）多视图联动；执行图只画主控制链和必要数据依赖，长链蛇形布局。这是"科研工作台"和"聊天框"的体验差距所在。

### S8. 可审计的实验记录规范

每次复现实验落一份文档：执行边界、DAG 状态、产物数、事件数、明确声明"smoke 不外推为完整训练结论"（`docs/experiments/`），另有意图识别 benchmark 报告。这与你"可评测、可审计"的偏好完全一致。

### 他聊天里提到但仓库里还没有的（作为设计理念吸收，需自己实现）

- **受限 ToT 选高信息增益消融实验**：预算有限时用受限树搜索挑"最值得跑"的消融组合——理念可用于任何实验选择场景。
- **Benchmark Adapter**：用户上传自己的数据，自动适配公开仓库的评测入口、重算指标并校验证据。
- **执行租约 / 预算控制 / 人工审批 / 迟到结果隔离**：长任务可靠性四件套。人工审批在跑高成本实验前尤其必要（Yuxi 的前端已有 approval composable 可参考交互）。
- 子 coding agent 模块、接入腾讯云 sandbox（对应下文 Y3 的 provisioner 抽象思路）。

**注意不要抄的坑**：Plan Store 纯内存（重启全丢）；沙箱服务挂载 `/var/run/docker.sock`（高特权）；无生产级认证。这三点 AGI-saber 现有方案（PostgreSQL 快照持久化、无 socket 挂载沙箱、JWT）都更好，融合时保留自己的。

## 四、从 Yuxi 吸收的点（平台工程层）

### Y1. 文档解析引擎矩阵（科研论文 PDF 质量的关键）⭐

MinerU（GPU 版面分析）/ MinerU 官方云 / PaddleX PP-Structure（表格）/ RapidOCR（CPU 轻量）/ DeepSeek OCR / PaddleOCR-VL 等 7 种引擎，系统默认 + 逐次可选，统一输出 Markdown 后入库；支持 ZIP、URL 白名单抓取。AGI-saber 目前只做文本抽取，扫描版论文、公式表格密集的论文解析质量上不去，这是 RAG 上游最值得补的一块。
参考：`backend/package/yuxi/knowledge/parser/`、`docs/advanced/document-processing.md`。

### Y2. 知识图谱的生命周期管理与推理增强（非补缺）

**修正**：AGI-saber 已具备"上传文档自动建图"——入库后异步调用 `KGStore.index_document`，逐 chunk 用 LLM 抽取实体关系写入 Neo4j（`apps/python-agent/internal/rag/rag.py` 入库钩子 + `internal/rag/kg.py`）。
因此从 Yuxi 吸收的不是建图本身，而是它围绕图谱的**工程化生命周期**：知识库级图谱管理（图数据随知识库创建/删除/重建走）、图谱构建质量与进度可观测、图谱推理式回答（多跳关系问题）。目标场景："这批论文里方法 A 和方法 B 的演进关系"。现有 per-chunk 抽取的质量和覆盖率也应先建评测再决定是否重构。
参考：`backend/package/yuxi/knowledge/graphs/`。

### Y3. Sandbox Provisioner 抽象（一层 API，多种承载）⭐

应用层只依赖 provisioner 的 HTTP API（创建/复用沙箱、拿 `sandbox_url`），底层 backend 可切 `docker` / `kubernetes` / `memory`；每线程稳定 `sandbox_id`、每沙箱独立 bridge 网络（沙箱间不可互访、不可达基础设施网络）、token 认证代理、idle reaper 自动回收、稳定路径命名空间（`/home/gem/user-data` 可写 + `/home/gem/skills` 只读，prompt/工具/下载接口共享同一路径语义）。
这层抽象正是"以后想接腾讯云 sandbox / 任何云沙箱"的正确姿势——加一个 backend 实现即可，应用层不动。
参考：`docker/`（sandbox-provisioner）、`docs/agents/sandbox-architecture.md`。

### Y4. Langfuse 端到端评估体系 ⭐

Agent 评估不自建评分/报表，接 Langfuse：dataset 管理 + experiment 运行 + trace 标记（`source=agent_evaluation` 等），CLI 驱动（`yuxi agent eval --dataset-name ... --agent-slug ...`），复用真实 worker 执行链路跑每条样例；知识库检索评估与 agent 端到端评估明确分离。与 DeepReport++ 里 baseline 对比驱动决策的习惯一脉相承——AGI-saber 改造前先建 eval，每个融合特性用数据验收。
参考：`docs/agents/agent-evaluation.md`、`backend/package/yuxi/knowledge/eval/`。

### Y5. Agent 能力中间件化组合

`BaseAgent` + `BaseContext` + middlewares（知识库/Skills/MCP/附件/沙箱按运行时上下文挂载）+ toolkits + backends 的分层：能力是"组合"上去的，不硬编码进某个 agent 或路由。AGI-saber 的 UnifiedAgent 内聚了很多能力，向科研场景扩展（新增实验类 agent）时建议借鉴这种挂载式结构，不必换 LangGraph。
参考：`backend/package/yuxi/agents/`、`ARCHITECTURE.md` 的架构不变量一节。

### Y6. API 与 Worker 进程分离（扩展现有 PG 队列，不引入 ARQ）

从 Yuxi 吸收的是**结构**：长耗时运行交给独立 worker 进程，API 进程只做请求/装配，前端 SSE/轮询消费事件。
**修正**：AGI-saber 已有 `PostgresRunQueue`（`apps/python-agent/internal/runtime/queue.py`），带 lease、heartbeat、cancel 和丢租约保护，且 `docs/platform_migration_plan.md` P1.2 已确立"先用 PostgreSQL 持久化队列、避免立即增加 Redis 依赖"的原则。因此正确做法是把实验任务迁入现有队列并将 worker 拆为独立进程；只有 benchmark 证明 PG 队列不满足吞吐/延迟时才考虑 Redis/ARQ。

### Y7. 其余可选借鉴

- **多租户与角色权限**：管理员配置知识库/模型/权限，用户只用——如果 AGI-saber 要给课题组用而非单人用，照此升级。
- **LITE 模式**：重依赖（图谱/评估/OCR）可整体跳过启动——比"连接失败再降级"更明确，冷启动快。
- **CLI**（`yuxi login` / `yuxi agent eval`）：评估和运维走 CLI，方便 CI。
- **架构文档规范**：ARCHITECTURE.md 只写稳定边界 + 架构不变量 + 反防御性编程准则，这套工程纪律值得搬。

## 五、融合后的目标形态

```
                 AGI-saber 科研助手（目标形态）
┌─────────────────────────────────────────────────────┐
│ 前端工作台：对话 + PDF 阅读 + DAG 看板 + 节点面板 + 产物区   │  ← S7
├─────────────────────────────────────────────────────┤
│ 知识层（保留自己的，补上游）                              │
│   文档解析矩阵(Y1) → 混合RAG(已有) → 文献图谱(Y2) → 记忆(已有)│
├─────────────────────────────────────────────────────┤
│ 实验执行层（新增，编排思路来自 Sea，做到 L1/L2）            │
│   Planner→Artifact契约DAG(S1/S2) → repo发现+原生入口识别(S3)│
│   → 持久沙箱工作区(S5) → ReAct依赖自愈(S4)               │
│   → 实验执行 → 指标重算与论文声明对比 → 幂等节点重跑(S6理念) │
│   全链产物挂 Claim→Experiment→Metric→Evidence→Conclusion │
│   证据契约，输出携带 L0-L3 复现等级标记                    │
├─────────────────────────────────────────────────────┤
│ 平台层（用 Yuxi 方案加固）                               │
│   PG队列Worker进程分离(Y6) + Provisioner沙箱抽象(Y3)      │
│   + Langfuse评估(Y4) + 快照持久化(已有) + 人工审批/预算     │
└─────────────────────────────────────────────────────┘
```

三条护城河叠加：**自己的知识层底座（检索质量+记忆） × Sea 的实验闭环 × Yuxi 的工程化**。三个项目各自都只占一角，融合完成后 AGI-saber 是唯一三层齐备的。

## 六、建议落地顺序（按阶段，每阶段有验收）

### 复现等级定义（贯穿所有阶段的验收语言）

| 等级 | 含义 | 证明了什么 |
| --- | --- | --- |
| **L0** | 编排链 smoke 跑通（受控生成脚本） | 系统能编排，不证明复现 |
| **L1** | 成功运行公开仓库**原生入口**（原始训练/评测命令，可缩小规模） | 环境与代码链路真实可用 |
| **L2** | 在缩小数据/算力条件下**重算论文指标**，与论文数值可比对 | 指标链路可信 |
| **L3** | 在接近论文条件下复现主要结论 | 论文声明被验证/反驳 |

系统输出必须明确标记达到哪一级；Sea 当前整体处于 L0。

### P0 — 定义可信科研闭环（先立契约，再跑链路）
1. **证据契约数据模型**：持久化 Run、Node、Artifact、Claim、Metric、Evidence（PostgreSQL，吸取 Sea 内存 Store 的教训）。实验结论必须能沿 `Claim → Experiment → Metric → Evidence → Conclusion` 回溯。
2. TaskGraph 扩展 Artifact 契约（S2）：节点声明输入/输出产物，调度校验传递。
3. **先抽象 Sandbox Provider 接口**（Y3 理念前置，只做接口不做多后端），再实现本地安全持久工作区（S5：session 复用 + 产物回传，保留现有安全加固、不挂 socket）。
4. 论文复现 Planner 模板（S1）+ repo_discovery 真实查询节点（S3）。
5. 第一版科研评测集与基线（最小可用即可，为后续每个特性提供对比锚点）。
- **验收**：一个 **L1** 案例（跑通某公开仓库原生入口）+ 一个**轻量 L2** 案例（选带小型公开数据集的论文，重算至少一项论文指标并给出与论文数值的偏差）；产物/事件/证据链可审计。L0 smoke 只作为回归测试，不算验收。

### P1 — 可靠性与论文输入质量
6. repo discovery 增强：候选仓库验证 + **原生执行入口识别**（README/scripts/Makefile 解析）。
7. ReAct 依赖自愈（S4）：动作白名单、镜像白名单、包替换白名单都真正实施，修复动作写入 artifact 可审计。
8. 基于持久 Artifact 的**幂等节点重跑**（S6 理念，自己实现——Sea 无现成代码可搬）。
9. 文档解析引擎升级（Y1，先接 MinerU 官方云 + RapidOCR 两档，不强依赖 GPU）。
10. 高成本/联网/GPU 实验的**预算控制与人工审批**（Sea 理念 + Yuxi approval 交互参考）。
11. Worker 进程分离（Y6）：扩展现有 `PostgresRunQueue`，实验任务全部迁入独立 worker 进程；**不引入 ARQ/Redis**，除非 benchmark 证明必要。
- **验收**：中断实验可单节点续跑且结果幂等；扫描版 PDF 入库后检索质量对基线可测量提升；一次超预算实验被正确拦截并走审批。

### P2 — 平台化与规模化
12. Provisioner 多后端（Y3 完整版）：Docker 之外增加腾讯云 sandbox / Kubernetes backend。
13. Benchmark Adapter（Sea 理念）：用户上传数据自动适配公开仓库评测入口、重算指标并校验证据；沉淀更多论文仓库适配器。
14. Langfuse 全量回归（Y4）：科研主链 dataset experiment 化，每个特性改动跑对比。
15. 图谱生命周期管理与推理增强（Y2）、科研工作台前端完整形态（S7）、多租户与资源治理（Yuxi 参考）。

## 七、关键参考文件速查

| 主题 | 路径 |
| --- | --- |
| Sea 模板/LLM Planner | `Sea-mult-agent/scholar-agent/backend/internal/planner/{planner.go,agent_planner.go}` |
| Sea 调度与仓库发现 | `Sea-mult-agent/scholar-agent/backend/internal/scheduler/{scheduler.go,repo_discovery.go,repo_prepare.go,reproduction_mode.go}` |
| Sea ReAct 依赖修复 | `Sea-mult-agent/scholar-agent/backend/internal/agent/coder.go` + `docs/plan/2026-04-23_dependency_install_react_retry.md` |
| Sea 断点重跑（仅设计文档，代码未落地） | `Sea-mult-agent/scholar-agent/docs/plan/2026-04-23_breakpoint_resume_node_snapshot.md` |
| AGI-saber 已有 KG 自动建图 | `AGI-saber-agent-platform/apps/python-agent/internal/rag/{rag.py,kg.py}` |
| AGI-saber 已有 PG 队列 | `AGI-saber-agent-platform/apps/python-agent/internal/runtime/queue.py` + `docs/platform_migration_plan.md` P1.2 |
| Sea 沙箱服务 | `Sea-mult-agent/scholar-agent/docker-sandbox/` |
| Sea 实验记录范式 | `Sea-mult-agent/scholar-agent/docs/experiments/` |
| Yuxi 沙箱编排 | `Yuxi/docs/agents/sandbox-architecture.md` |
| Yuxi 评估体系 | `Yuxi/docs/agents/agent-evaluation.md` |
| Yuxi 文档解析 | `Yuxi/docs/advanced/document-processing.md` + `backend/package/yuxi/knowledge/parser/` |
| Yuxi 图谱构建 | `Yuxi/backend/package/yuxi/knowledge/graphs/` |
| Yuxi 架构不变量 | `Yuxi/ARCHITECTURE.md` |
