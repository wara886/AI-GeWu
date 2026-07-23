# 平台化迁移方案

## 1. 目标与基线

本方案用于在不改变现有客户端体验和公开行为的前提下，把当前集中式实现逐步迁移为边界清晰、可恢复、可观测的 Agent 平台架构。迁移参考成熟项目的 Router / Service / Repository / Agent / Middleware 分层和持久化任务模型，但不以复制框架、目录或依赖为目标。

迁移前稳定基线已经冻结：

- Git commit：`4db6664d2737942f459d68a51c591b54659974e3`
- Git tag：`pre-platform-migration-20260719`
- Python：`452 passed`
- Vue：`5 passed`
- Vue production build：通过
- Client smoke：`CLIENT_SMOKE_OK http://127.0.0.1:8080`
- `git diff --check`：通过

基线提交只包含源码、测试、文档和可复现 benchmark。用户上传的多模态产物、下载论文、密钥和本地实现对比文档不进入 Git。

## 2. 不可破坏的产品契约

迁移期间以下行为必须保持兼容：

1. `/api/chat` 和 `/api/chat/stream` 的请求字段、响应字段和错误语义不变。
2. SSE 现有事件继续可用，包括 `start`、`stage`、`route`、`graph_ready`、`node_start`、`step`、`node_done`、`tool_call`、`rag_result`、`token`、`delta`、`final` 和 `done`。
3. 普通聊天、RAG、联网增强、工具、Skill、多模态、学习计划、多 Agent 和意图澄清的路由结果不变。
4. 知识库开关、联网开关、附件上传、图片粘贴、取消、会话、任务快照、来源面板和产物抽屉保持可用。
5. RAG 缺少证据时继续回退通用模型，不能恢复为拒答。
6. 已完成的下载、命令和其他副作用不能因重连或恢复被重复执行。
7. 用户数据、记忆、文档、Skill、任务和产物继续按 `user_id` 隔离。
8. 现有浅色、深色和自动主题、响应式布局及消息渲染不因后端迁移改变。
9. 未完成完整验收前，不删除旧实现，不进行破坏性数据库迁移，不改变默认执行路径。

## 3. 迁移原则

### 3.1 绞杀式迁移

旧实现继续作为可运行 Facade。每次只抽取一个边界，调用方先切到兼容接口，确认行为一致后再删除被替代的内部逻辑。禁止一次性重写 `UnifiedAgent`、`handler.py` 或整个前端。

### 3.2 默认旧路径

新增实现必须有特性开关。迁移阶段默认走旧路径；新路径先做测试、影子执行或影子写入。只有通过门禁后才能改为默认新路径，旧路径至少保留一个稳定阶段。

### 3.3 数据库只做加法

P0/P1 只允许新增表、列和索引，不删除、不改名、不收紧旧字段。应用回退后允许新表闲置，不能要求同步回滚生产数据。

### 3.4 前台与后台分流

普通聊天、简单 RAG 和快速工具继续前台流式执行。论文日报、大文档解析、多 Agent 研究、报告生成和长耗时沙箱任务才进入后台 Worker。不能为了架构统一让所有对话排队。

### 3.5 结果优先

迁移只有在可靠性、恢复能力、可维护性或用户体验至少一项得到可验证改善，并且其他核心指标没有越过回退阈值时才能保留。没有正向收益的复杂度不进入主线。

## 4. 目标边界

```text
HTTP / SSE Router
        |
        v
Application Services
        |
        +---- Intent / Context / Middleware
        |
        +---- Agent / RAG / Skill / Tool / Runtime
        |
        v
Repositories
        |
        v
PostgreSQL / Milvus / Elasticsearch / Neo4j / Kafka / Filesystem
```

建议逐步形成以下包边界：

```text
internal/
  handler/          HTTP、SSE、鉴权适配
  services/         chat、run、document、skill 等用例
  repositories/     会话、任务、事件、快照、产物持久化
  middleware/       附件、记忆、Skill、摘要、Token、权限
  agent/            意图、规划、模型与工具编排
  runtime/          DAG、状态机、取消、重试、恢复
  rag/              检索、融合、重排、准入与生成
  skills/           Skill 生命周期与领域工作流
  sandbox/          执行后端与安全策略
  infra/            连接和基础设施适配
```

目录名称不是交付目标。真正目标是依赖方向稳定、状态所有权明确、模块可以独立测试和回退。

## 5. 优先级总览

| 优先级 | 阶段 | 用户价值 | 默认路径变化 |
| --- | --- | --- | --- |
| P0 | 契约冻结与分层抽取 | 降低路由串扰和回归风险 | 不变 |
| P1 | 持久化任务、Worker、事件恢复 | 长任务可离开、可重连、可取消、可恢复 | 仅长任务 |
| P2 | 文件工作区、能力配置、沙箱 Provisioner | 统一附件和产物，提升扩展性 | 分功能开启 |
| P3 | 管理控制台、组织权限、数据飞轮 | 平台化运营与企业场景 | 独立页面 |

## 6. P0：契约冻结与分层抽取

### P0.1 建立行为契约

做什么：

- 为 chat、RAG、web、tool、Skill、多模态、意图澄清和取消保存请求/响应契约夹具。
- 为 SSE 保存事件名称、顺序约束和关键字段契约。
- 把 `CLIENT_MANUAL_ACCEPTANCE.md` 中 P0 场景转成可重复的 API 验收。
- 固定桌面和移动端关键截图，检查布局、主题、按钮和过程面板。

怎么做：

- 先补 Characterization Tests，不修改业务逻辑。
- 对动态模型正文只检查路由、来源、结构和关键事实，不做全文字符串快照。
- 对工具副作用使用 mock、临时目录或 Docker 隔离夹具。

边界条件：

- 不新增产品功能。
- 不修改 Prompt、路由阈值、RAG 排序或前端视觉。
- 不把真实用户对话、图片和文档写入测试夹具。

完成门禁：

- 当前 `452 + 5` 项测试继续通过。
- Contract suite 覆盖所有公开模式和 SSE 事件。
- 真实客户端 Smoke 与手工 P0 验收通过。

### P0.2 抽取 ChatService

做什么：

- 新增 `ChatService` 作为聊天用例入口。
- Handler 只负责解析请求、鉴权、配额、调用 Service 和序列化响应。
- `UnifiedAgent` 暂时保留为 Facade，内部行为不变。

怎么做：

- 第一阶段 `ChatService` 只委托现有 `agent.process_with_options*`。
- 把 `_response_to_dict`、usage 记录和错误映射收敛为稳定接口。
- 使用 `AGI_CHAT_SERVICE_V2` 控制新旧入口，默认关闭。
- 测试环境对同一输入执行新旧入口，比较 mode、task、tool_call、sources、diagnostics 和事件结构。

边界条件：

- 不移动路由、RAG、记忆和 Skill 逻辑。
- 不改变 FastAPI endpoint、状态码和 JSON 字段。
- 不让 Service 依赖 FastAPI Request、Header 或 Response 类型。

完成门禁：

- 新旧入口契约比较全部通过。
- 普通聊天首事件 P95 相对基线退化不超过 10%。
- 关闭开关后可立即恢复旧入口。

### P0.3 抽取 Repository

做什么：

- 为会话、任务快照、长期记忆、Skill 状态和产物定义 Repository Protocol。
- 现有 PostgreSQL/文件系统调用先通过 Adapter 接入，不重写 SQL。
- 明确每份状态的唯一 Source of Truth。

怎么做：

- 一次只迁移一种数据，顺序为快照、会话、Skill 状态、产物、记忆。
- 原实现与 Adapter 进行双读比较，只有一致后才切换读取路径。
- 所有 Repository 方法必须显式接收 `user_id` 或 owner context。

边界条件：

- 不合并不同用户的数据表或目录。
- 不在 Repository 中调用模型、路由或工具。
- 不进行数据回填和破坏性 schema 变更。

完成门禁：

- 所有 owner 隔离测试、越权测试和并发测试通过。
- 新旧读取结果一致；不一致时保持旧路径并记录差异。

### P0.4 抽取横切 Middleware

做什么：

- 把附件上下文、记忆装配、Skill 注入、摘要、Token 统计和权限检查定义为有顺序的 Middleware。
- 固定执行顺序和输入输出类型，消除在路由分支中的重复拼接。

怎么做：

- 先用 Adapter 包装现有函数，不改变函数内容。
- 每个 Middleware 输出结构化 trace，记录是否执行、耗时和预算。
- 对 Prompt Context 做 hash/长度比较，确保迁移前后内容一致。

边界条件：

- 不在 Middleware 内选择最终意图或直接执行工具。
- 不因某个可选 Middleware 失败而阻断普通回答；权限 Middleware 除外。
- 不改变上下文预算和摘要触发阈值。

完成门禁：

- 相同输入的新旧 Context hash 一致，允许的差异必须有审计记录。
- Token 使用和回答质量没有显著回退。

## 7. P1：持久化任务与后台执行

### P1.1 建立持久化 Run 模型

做什么：

- 新增 `agent_runs`、`agent_run_events` 和 `agent_checkpoints`。
- 定义 `queued -> running -> completed/failed/cancelled/interrupted` 状态机。
- 每个事件具有单调递增 `seq`，每个任务具有 `user_id`、`idempotency_key` 和版本化 executor 信息。

怎么做：

- 第一阶段只影子写入，不从新表驱动客户端。
- 任务和事件持久化失败时记录告警，但不影响旧路径回答。
- 对照现有 Runtime snapshot，验证终态、节点和时间线一致。

边界条件：

- 新表只做加法，不替换现有快照表。
- 影子写入不允许增加模型调用或工具调用。
- 状态转换必须使用 compare-and-set，禁止终态回到 running。

完成门禁：

- 影子任务终态与现有 Runtime 一致率为 100%。
- 并发写入、重复请求和服务异常测试通过。
- 写入开销不使前台请求 P95 增加超过 10%。

### P1.2 引入 Queue/Worker，先试点论文日报

做什么：

- 定义 `RunQueue` 和 `RunWorker` 接口。
- 先使用 PostgreSQL 持久化队列，避免立即增加 Redis 依赖。
- 仅把论文日报、再下载两篇、重试和取消迁入 Worker。

怎么做：

- API 创建任务后立即返回 `run_id`。
- Worker 领取带 lease 的任务，定期 heartbeat；lease 过期后允许安全接管。
- 原论文任务接口继续兼容，内部映射到新 Run。
- 保留 `AGI_BACKGROUND_RUNS_ENABLED=false`，关闭后走现有实现。
- 只有 PostgreSQL 队列无法满足吞吐和事件延迟时，才基于 benchmark 评估 Redis/ARQ。

边界条件：

- 普通聊天、RAG、联网和快速工具不入队。
- 同一用户论文任务继续串行，不同用户允许受限并行。
- DOI、arXiv ID、标题、URL 和 SHA-256 去重规则不变。
- Worker 重试不得重复下载、覆盖旧任务或重复生成同名产物。

完成门禁：

- 论文任务完成率不低于基线。
- API 首次返回任务状态的时间明显低于完整任务耗时。
- 重复副作用计数为 0。
- Worker 重启后任务可继续，客户端重新打开后状态可恢复。

### P1.3 可重连事件流与精确取消

做什么：

- 从持久化事件表向 SSE 补发遗漏事件。
- 支持 `Last-Event-ID` 或等价的 `after_seq`。
- 取消按 `user_id + run_id` 定位，并传播到当前节点。

怎么做：

- 保留现有 SSE 事件名；新增字段只能向后兼容。
- 客户端断线重连时先补历史事件，再订阅实时事件。
- 终态事件幂等，前端按 `run_id + seq` 去重。

边界条件：

- 无活动任务的 cancel 继续是 no-op，不能污染后续请求。
- 不能把其他用户任务的事件补发给当前用户。
- `final` 和 `done` 最多各渲染一次。

完成门禁：

- 断网、刷新页面、切换会话和服务短暂重启后均能恢复进度。
- 事件乱序、重复和越权测试全部通过。
- 取消后不再启动新的副作用节点。

### P1.4 GraphRuntime 精确恢复

做什么：

- 持久化 TaskGraph、节点 attempt、输入 hash、结果 receipt 和 pending 状态。
- 从 checkpoint 恢复未完成节点，不重新规划已完成节点。
- 为副作用工具增加幂等 receipt。

怎么做：

- 先在固定 benchmark 和 mock executor 中实现。
- 再试点只读检索节点和论文分析节点。
- 最后才允许下载、文件写入和沙箱命令参与恢复。
- executor 定义变化时提高版本号，旧 checkpoint 不兼容则明确失败，不猜测恢复。

边界条件：

- 未声明幂等或没有 receipt 的副作用节点不能自动重放。
- Prompt、工具 schema 或 executor 版本不一致时禁止静默恢复。
- 恢复不能绕过权限、风险确认和当前用户所有权检查。

完成门禁：

- 已完成节点重放次数为 0。
- pending 节点恢复结果与完整执行一致。
- 恢复失败时保留原快照和可读错误，不破坏已有产物。

### P1.5 按收益扩展后台任务

扩展顺序：

1. 论文日报。
2. 大文档解析和批量入库。
3. 多 Agent 研究与报告生成。
4. 长耗时沙箱任务。

每扩展一种任务都必须独立开关、独立验收、独立提交。普通聊天不在 P1 后台迁移范围内。

## 8. P2：平台能力补齐

### P2.1 统一文件工作区

- 建立 `uploads/outputs/reports/artifacts` 虚拟路径。
- 原始文件、解析 Markdown、RAG 文档和任务产物建立显式关系。
- 增加 Word、PPT、Excel 解析 Adapter；不改变现有 PDF、图片和音频路径。

### P2.2 Agent、Skill、MCP 配置化

- 把模型、工具、Skill、MCP、知识库范围和子 Agent 绑定保存为版本化配置。
- 保留当前 Skill 白名单、固定 Commit、manifest 校验、适配层和 trace。
- 第三方 Skill 默认只读，不因配置化放宽网络、文件或命令权限。

### P2.3 Sandbox Provisioner

- 从当前 Docker Sandbox 抽取 provider 接口和独立 Provisioner。
- 先支持本地 Docker 每任务/线程沙箱、独立网络、空闲回收。
- Kubernetes 只有在本地 Provisioner 稳定且存在真实部署需求时才评估，不作为迁移完成条件。

P2 每项都必须以独立功能开关上线，不能和 P0/P1 同时大范围修改。

## 9. P3：管理与数据飞轮

- 增加 Agent 配置页、任务中心、文件工作区、Skill/MCP 管理页和评测仪表盘。
- 根据真实企业场景再决定是否增加组织、部门和 RBAC，不为展示堆权限模型。
- 把用户反馈、路由、检索、工具、模型、引用、Token、费用和终态结果关联到统一 trace。
- 建立 bad case 回流、人工标注、离线回归和版本对比流程。

P3 不阻塞核心产品交付，也不能以管理页数量衡量完成度。

## 10. 统一验收门禁

每个阶段提交前必须执行：

```bash
cd apps/python-agent
PYTHONPATH=. .venv/bin/pytest -q
.venv/bin/python scripts/client_smoke.py --base-url http://127.0.0.1:8080

cd frontend/vue-tools
npm test
npm run build

cd ../../../..
git diff --check
```

阶段涉及对应功能时还必须执行：

- `scripts/release_acceptance.py`
- 论文 Skill 真实 dry-run、一次可控 live run、取消、重试和去重验收
- GraphRuntime benchmark、retry、race、cancel、snapshot resume
- 桌面和移动端真实浏览器截图
- `CLIENT_MANUAL_ACCEPTANCE.md` 中受影响场景
- 用户隔离、越权、路径穿越、命令风险和密钥脱敏测试

## 11. 性能与质量阈值

以下任一条件触发停止并回退新路径：

- Python、Vue、build、Smoke 或受影响手工验收失败。
- API/SSE 公开契约出现不兼容变化。
- 普通聊天首事件或总耗时 P95 相对基线退化超过 10%。
- RAG 严格验证集 NDCG@10、Recall@10 或 Hit@10 下降超过 0.01 绝对值。
- 论文下载、命令、文件写入等副作用出现任何重复执行。
- 任务重连丢失事件、跨用户事件泄漏或终态重复渲染。
- 客户端出现明显布局、主题、滚动、按钮、附件或过程面板回归。
- 新依赖导致默认开发环境无法一条命令启动，且没有可用降级路径。
- 新架构增加复杂度但没有可测量的可靠性、恢复能力或用户体验收益。

性能阈值必须用同一机器、同一夹具和多次运行的中位数/P95 比较，不能用单次结果判断。

## 12. 动态调整与撤销规则

1. 发现负向影响后立即关闭对应 feature flag，恢复旧路径。
2. 保留失败数据、trace 和 benchmark，不在失败状态继续叠加新阶段。
3. 使用 `git revert <stage-commit>` 撤销阶段提交；禁止用 `git reset --hard` 覆盖其他改动。
4. 数据库迁移必须保持旧代码可运行；若旧代码不能兼容新增 schema，则该迁移不得进入主线。
5. 定位问题后只调整当前阶段范围，不同时修改上游路由、Prompt、RAG 和前端视觉。
6. 调整后重新执行目标测试、全量测试、真实客户端验收和性能对比。
7. 连续两次无法证明正向收益时，取消该迁移方案，记录原因并保留当前稳定实现。

## 13. Git 执行规范

- 每个编号阶段使用独立分支和独立提交，例如 `migration/p0-chat-service`。
- 开工前确认工作区干净，并记录当前基线 commit。
- 一个提交只包含一个边界迁移及其测试，不混入视觉改版或新产品功能。
- 阶段通过全部门禁后才能合并；合并后仍保留旧路径和开关至少一个阶段。
- 推送远端前再次扫描密钥、用户上传内容、论文 PDF、报告和本地对比文档。
- 迁移计划可以动态调整，但调整原因、指标和取舍必须写入本文档的执行记录。

## 14. 执行顺序与停止点

严格执行顺序：

```text
P0.1 契约冻结
  -> P0.2 ChatService
  -> P0.3 Repository
  -> P0.4 Middleware
  -> P1.1 Run 影子持久化
  -> P1.2 论文 Worker 试点
  -> P1.3 SSE 重连和精确取消
  -> P1.4 Graph checkpoint 恢复
  -> P1.5 按收益扩展
  -> P2/P3 独立立项
```

P0 完成后设置第一个人工停止点，确认客户端无回归再进入 P1。论文 Worker 试点完成后设置第二个人工停止点，只有真实长任务体验得到改善才继续扩展。

## 15. 执行记录

| 日期 | 阶段 | Commit | 结果 | 指标变化 | 决策 |
| --- | --- | --- | --- | --- | --- |
| 2026-07-19 | 迁移前基线 | `4db6664` | 通过 | 452 Python、5 Vue、build、Smoke 通过 | 冻结并打 tag |
| 2026-07-19 | P1.4 checkpoint 与只读试点门禁 | 本地提交见 Git 历史 | 通过 | `512 passed`；严格恢复只执行 pending 节点，已完成副作用重放 0 次；固定 I/O 加速比约 1.943x | 只读恢复独立路由默认关闭；副作用与未知执行器拒绝恢复 |
| 2026-07-19 | P1.4 Worker 租约与自动接管 | `c9bed8f` | 通过 | `522 passed`；真实 RAG 恢复试点 13/13；活跃租约返回 409，旧 Worker 事件与终态写入均被拒绝 | 默认恢复开关保持关闭；仅过期租约允许原子接管 |
| 2026-07-19 | P1.5 后台 Worker 租约丢失传播 | `603174f` | 通过 | `525 passed`；真实 PostgreSQL 试验确认旧 handler 停止、新 Worker 不继承旧信号、接管后仅完成一次 | 保留论文 Worker 试点；其他长任务暂不扩展 |
| 2026-07-19 | P1.5 大文档后台入库前置审计 | 不适用 | 暂缓 | 现有上传原文件未持久化；RAG 跨 PostgreSQL、Milvus、Elasticsearch、Neo4j 分步写入，缺少取消后的不可见 staging 与恢复源文件 | 直接后台化存在半入库和无法续跑风险；先实施 P2.1 文件工作区，再重新评审 |
| 2026-07-19 | P2.1 持久化原文件 staging | `3dbcbee` | 通过 | `532 passed`、5 Vue、build、Smoke；真实上传验证同用户去重、跨用户隔离、固定 `.source`、状态映射和内部路径隐藏 | 默认关闭；仅建立可恢复源文件与元数据边界，尚未启用大文档后台入库 |
| 2026-07-19 | P1.5 大文档不可见 staging 门禁 | `4097148` | 通过 | `532 passed`；真实 PostgreSQL 验证 staging 不进入 allowed/list/recent，publish 后一次可见，失败 staging 可清理 | 同步入库默认 `visible=TRUE`；后台 chunk 在完整发布前保持不可见 |
| 2026-07-19 | P1.5 可恢复大文档入库 Worker | `481beee` | 通过 | `538 passed`、5 Vue、build、Smoke；真实 202 成功、运行中取消、SIGKILL 后同 task 接管；恢复任务 attempts=2，175 chunks 无重复 | 文件工作区与 Worker 均默认关闭；客户端 UI 暂不启用后台上传路径 |
| 2026-07-19 | P1.5 多 Agent 研究报告后台化 | `01e799e` | 通过 | `542 passed`；新增统一后台事件/结果契约、租约守卫的 Markdown 报告发布、用户隔离与失租约禁写 | `AGI_RESEARCH_REPORT_WORKER_ENABLED=false`；普通聊天和普通多 Agent 短答不排队 |
| 2026-07-19 | P1.5 长耗时沙箱后台化 | `456eb99` | 通过 | 专用队列、最长 300 秒执行、进程级取消、结构化 JSON 产物、租约失效禁写 | `AGI_SANDBOX_TASK_WORKER_ENABLED=false`；快速沙箱命令仍走原同步路径 |
| 2026-07-20 | P1.5 客户端后台任务中心 | `737b46e` | 通过 | `544 passed`、5 Vue、build、Client Smoke；真实浏览器复查五列任务页无控制台错误；真实沙箱任务取消后 2 秒内无残留进程 | 按原 `task_id` 轮询事件与结果；刷新后恢复，支持取消和产物下载；后台开关默认关闭 |
| 2026-07-20 | P2.1 文件工作区生命周期收口 | `71dfc68` | 通过 | 原子删除失败回滚、跨用户隔离、失败任务新 ID 重试、过期输出清理；真实 PostgreSQL 验证产物列表/删除/取消后重试 | 上传原文不自动过期；`AGI_FILE_WORKSPACE_CLEANUP_ENABLED=false`；活跃任务占用文件返回 409 |
| 2026-07-20 | P1.5 后台 Worker 状态可观测 | `c309985` | 通过 | `548 passed`、5 Vue、production build、Client Smoke；健康检查暴露各后台 Worker 的启用状态 | P1 核心迁移收口；后台能力继续默认关闭，P2/P3 独立推进 |
