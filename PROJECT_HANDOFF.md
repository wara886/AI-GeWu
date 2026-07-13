# AGI-Saber 项目进度与后续交接

> 更新日期：2026-07-13
> 主仓库：<https://github.com/wara886/AGI-saber>
> 主分支：`main`
> 功能基线提交：`e967385`（交接文档会在其后的独立提交中加入）
> 主实现：Python + FastAPI + 原生 Web 客户端
> 用途：给另一台电脑上的 Codex 快速恢复项目上下文，避免重复修改已经验收通过的功能。

## 1. 一页结论

AGI-Saber 当前已经不是简单聊天 Demo，而是一个可运行的个人学习与科研 Agent 客户端，
具备通用对话、Hybrid RAG、联网搜索、多轮上下文、长期记忆、工具、Docker 沙箱、SkillHub、
多 Agent、任务快照、trace/replay/resume 和结构化 SSE 前端。

当前版本已经达到：

- 本地完整演示可用。
- 主用户流程和主要联动回归已通过。
- 适合作为简历项目和工程化案例继续包装。
- 尚未达到公开互联网多租户生产部署标准。

当前主要工作不再是继续机械对齐其他语言版本，而是补齐以下产品深度：

1. 持久化、按真实 Token 触发的多轮上下文压缩与费用统计。
2. Skill 的用户隔离、语义触发、权限 manifest 和冲突管理。
3. 光学科研场景所需的 LaTeX/公式展示、引用和可复现实验产物。
4. 文档增量更新、索引一致性和来源可追溯闭环。
5. 延迟、Token、费用和各阶段耗时的可观测性。
6. CORS、认证、默认密钥、限流和部署方式的生产安全加固。

## 2. 产品定位与已确认设计原则

### 2.1 产品定位

产品定位为“程序员技术学习 + 个人科研工作流助手”，而不是单纯知识库问答页面。

当前重点使用场景：

- 普通技术问题直接使用通用模型回答。
- 打开技术知识库后，优先使用内置技术文档和用户上传资料。
- 动态事实和最新信息通过 Tavily 联网检索。
- 对模糊且高成本的意图显示三个候选操作和自定义输入。
- 对代码、计算和命令任务按安全等级进入 Docker 沙箱。
- 对复杂任务保留结构化过程、任务快照和恢复能力。
- 通过项目 Skill 提供光学科研、RAG 审计、Runtime 诊断和模型实验设计工作流。

### 2.2 不能回退的交互原则

- 知识库关闭时，普通问题必须发挥通用模型能力，不能回答“知识库没有依据”。
- 知识库开启但没有直接证据时，必须回退通用模型，不能无意义拒答。
- 明确时间、天气、联网和命令意图不能被 RAG 开关抢走。
- 明确选择“查知识库”时自动启用 RAG，不要求用户再次打开开关。
- 只有 Agent 确实拿不准时才显示澄清选项，不能每个问题都询问。
- 跟进问题必须继承最近主题，例如“Docker 和 K8s 怎么学”之后的“制定学习计划”。
- 未指定语言的算法和代码问题默认 Python。
- 代码、JSON 和命令输出保留原始结构，不能为了短答进行二次重写。
- 联网回答不允许出现 `[1]`、`[2][3]`、时间戳式伪引用或不同子问题来源混用。
- 最终答案和思考、动作、观察、检索、沙箱信息分层展示。

## 3. 当前架构

```mermaid
flowchart TB
  User[用户] --> UI[单页 Web 客户端]
  UI --> API[FastAPI + JWT + SSE]
  API --> Router[规则与状态意图路由]
  Router --> Chat[通用模型]
  Router --> RAG[Hybrid RAG]
  Router --> Runtime[Tool / ReAct / Multi-Agent]

  RAG --> Milvus[Milvus Dense]
  RAG --> ES[Elasticsearch BM25]
  RAG --> KG[Neo4j Graph Recall]
  RAG --> PG[(PostgreSQL Chunks)]

  Runtime --> Tools[天气 / 联网 / 文档 / MCP]
  Runtime --> Sandbox[Docker Sandbox]
  Runtime --> Agents[research / writer / review]

  API --> Memory[STM / Summary / LTM / Preference]
  Memory --> PG
  API --> Snapshot[Trace / Replay / Resume]
  Snapshot --> PG
  API --> SkillHub[Curated SkillHub]
  API --> Kafka[Kafka Audit]
```

详细边界见 `docs/architecture.md`。

## 4. 功能完成度

| 模块 | 状态 | 当前实现 | 仍需处理 |
| --- | --- | --- | --- |
| 通用对话 | 已完成 | OpenAI-compatible API，默认短答，代码默认 Python | 增加模型级 Token/费用统计 |
| SSE 流式输出 | 已完成 | 真实 token 流，结构化 `stage/route/tool/rag/final/done` 事件 | 增加首 token 和阶段耗时仪表 |
| 意图路由 | 基本完成 | 规则、开关、历史主题、候选澄清和 override | Skill 明确命中时仍可能过度澄清 |
| 学习计划 | 已完成 | 可继承上轮 Docker/K8s 等主题，可结合 RAG 来源和 Mermaid | 进一步稳定长对话主题继承 |
| Hybrid RAG | 已完成 | Milvus + ES + Neo4j + RRF + metadata/upload boost + reranker + gate | 文档增量更新和索引一致性继续强化 |
| RAG 无证据回退 | 已完成 | 自动转通用模型并标记来源类型 | UI 可更明确区分“库内证据”和“模型补充” |
| PDF/Markdown/TXT 上传 | 已完成 | 上传、切片、入 PostgreSQL/ES/Milvus/Neo4j，上传文档优先 | 跨电脑需重新导入或迁移数据卷 |
| 联网增强 | 已完成 | Tavily、复合问题拆分、时效词扩展、来源过滤和命名链接 | 仍依赖搜索结果质量和模型事实判断 |
| 联网引用 | 已完成 | 删除数字脚注，按子问题平衡来源，优先官方/Reuters/FIFA 等 | 可增加域名信誉配置和引用覆盖率诊断 |
| 长期记忆 | 已完成 | 用户隔离、偏好、importance、TTL、superseded、quarantine | 缺少更完整的记忆图谱演化和管理 UI |
| 对话压缩 | 部分完成 | 超过消息阈值后规则摘要，保留最近消息 | 摘要不持久化，未按真实 Token 触发，无费用统计 |
| 多 Agent | 已完成 | research/writer/review，最终模型统一润色 | 延迟较高，需更强的阶段可观测性和并发收益证明 |
| 工具系统 | 已完成 | 时间、天气、联网、RAG、文档、命令、HTTP MCP | MCP 生产权限、私网地址和凭证边界需继续强化 |
| Docker 沙箱 | 已完成 | 无网络、只读根、drop caps、资源限制、命令风险分级 | 产物目录和跨任务 artifact 生命周期可增强 |
| Runtime | 已完成 | task_id、状态机、节点、retry、replan、取消和软失败 | 尚非真正通用并发 DAG 调度器 |
| Trace/Replay/Resume | 已完成 | 用户隔离、成功/失败轨迹、状态恢复且不重放副作用 | 可增加统一 trace 时间轴和导出 |
| SkillHub | 基本完成 | 四个项目 Skill、安装/启用/停用/卸载、SHA-256、渐进加载 | 当前全局安装、关键词匹配、无权限/冲突 manifest |
| 前端主题 | 已完成 | 自动/浅色/深色，自动模式跟随系统 | 继续做视觉细节即可，不应大改已有结构 |
| Markdown/代码 | 已完成 | 标题、列表、链接、表格、分隔线、代码高亮、行号、复制 | 尚未支持 LaTeX/KaTeX |
| Mermaid | 已完成 | 学习路径和架构图渲染 | 复杂图的移动端缩放和导出可增强 |
| 用户体系 | 本地可用 | 游客、注册、登录、PBKDF2、签名 token | 默认 auth secret 和 guest user_id 不适合公网多租户 |
| Kafka 审计 | 已完成 | 结构化运行事件写 Kafka | 缺少可视化检索和告警面板 |
| 降级策略 | 已完成 | Milvus/ES/Neo4j/Kafka 单项失败不阻断启动 | 需要故障注入和 SLA 级验证 |

## 5. 最近完成的重要修复

### 5.1 路由与回答体验

- 修复知识库关闭时普通问题仍误进 RAG。
- 修复知识库开启后明确工具意图被 RAG 抢走。
- 修复 RAG miss 直接拒答，改为通用模型兜底。
- 增加低置信度意图澄清：三个候选操作 + 自定义输入。
- 学习计划可以继承上轮主题。
- “记住/偏好”请求优先进入记忆流程，不再误走 RAG。
- 普通技术回答收紧为短而直接，但代码和 JSON 不做破坏性压缩。
- 多 Agent 最终增加统一整理，避免内部草稿直接拼接给用户。

### 5.2 RAG 与文档

- 修复 Milvus 本地 BGE-M3 路径和 1024 维一致性。
- 三路检索支持并行、超时和独立降级。
- 加入 metadata tags、上传文档 boost、本地 reranker 和答案准入。
- 支持知识库无证据后回退通用模型。
- 修复上传文档查看 404、文档 API 与 RAG 来源割裂等问题。
- 支持文档版本化、重新入库和报告保存。

### 5.3 并发、取消与用户隔离

- 修复取消信号污染后续 RAG 请求。
- 修复直接 RAG diagnostics 串入上一题状态。
- 修复子线程读取默认用户记忆，导致用户身份串扰。
- 停止按钮只取消当前用户任务。
- 不同用户的记忆、偏好、runtime、取消和快照已隔离。

### 5.4 前端

- 自动主题可解析为系统浅色/深色，并支持显式模式。
- 发送和停止按钮改为比例合适的圆形图标。
- 个人资料、技术文档库、近期对话和最近任务可折叠。
- 过程信息统一进入可折叠面板。
- 代码块支持语法颜色、行号和复制。
- Mermaid 架构图可渲染。
- Markdown 表格和 `---` 分隔线已修复。
- README 首页图已替换为真实客户端截图。

### 5.5 联网回答

- 复合问题按子问题拆分搜索。
- 禁止用一个人物或事件的来源支持另一个问题。
- 删除 `[1]`、`[2][3]`、`[1:25:36]` 等噪声引用。
- 来源改为有意义的标题链接，不再显示“来源 1”。
- 过滤 Bilibili、知乎、Reddit、微博、抖音等低可信社交来源。
- FIFA、Olympics、Reuters、官方站点优先。
- 对“最新/已确认”等动态事实增加更严格判断，`would like`、`appears` 等不能当正式确认。

### 5.6 SkillHub

当前只保留四个与项目叙事相关的 Skill：

| ID | 作用 |
| --- | --- |
| `optics-research` | 非成像光学、CPC、公式审计、计算和仿真验证 |
| `rag-quality-audit` | 语料、索引、召回、融合、重排、准入与生成根因分析 |
| `agent-runtime-diagnostics` | SSE、trace、snapshot、取消、重试、串扰和恢复诊断 |
| `ml-experiment-design` | 数据切分、8 卡 H100、基线、消融和复现实验设计 |

Skill 是工作流指令，不是事实来源，也不会获得额外工具权限。权威调用证据是 API 返回的
`skill_traces`，而不是回答文本里是否提到 Skill 名称。

## 6. 当前质量基线

### 6.1 最近完整验证

2026-07-13 在真实服务 `http://127.0.0.1:8080` 上验证：

- `300 passed` Python 单元测试。
- `CLIENT_SMOKE_OK`。
- `TRACE_RECOVERY_OK`。
- 四个项目 Skill 完整 lifecycle 通过。
- Docker 非成像光学科研工作流通过。
- 产品 RAG 体验门禁 `49/49` 通过。
- 完整产品验收 `8/8` 通过。
- 带真实天气与 Tavily 的外部验收 `9/9` 通过。
- PostgreSQL、Milvus、Elasticsearch、Kafka、Neo4j 均 connected。
- Docker sandbox 和本地 BGE-M3 向量检索均 ready。

完整门禁命令：

```bash
cd apps/python-agent
.venv/bin/python scripts/release_gate.py \
  --base-url http://127.0.0.1:8080 \
  --rag-quality
```

### 6.2 RAG 内部工程基线

这些指标用于工程回归，不应直接写成“客户端回答正确率”：

- 冻结 v2.19 retrieval-only：`NDCG@10=0.7246`。
- 冻结 v2.19 retrieval-only：`Recall@10=0.6480`。
- 冻结 v2.19 retrieval-only：`Hit@10=0.9800`。
- 数据规模：1,500 documents、18,307 chunks、150 queries。
- 产品侧另有 49 条技术、越界和混合问题 gate。

README 已删除公开的 RAG 测评状态和测试数量，但 benchmark 工程仍保留作为本地回归基础。

### 6.3 最近一次验收耗时参考

以下只是当前机器上的观测，不是正式 SLA：

| 路径 | 大致耗时 |
| --- | ---: |
| 普通 chat | 1.5 - 4 秒 |
| RAG miss 后通用回退 | 4 秒左右 |
| 上传文档 RAG | 8 - 10 秒 |
| 多 Agent | 14 - 21 秒 |
| 带 RAG 的学习计划 | 24 - 39 秒 |
| 四个 Skill lifecycle | 约 95 - 165 秒总计 |

## 7. 已知问题与待优化优先级

当前没有阻断本地演示的 P0 缺陷。以下是下一阶段应按顺序处理的问题。

### P1-1 持久化滚动摘要与真实 Token 管理

当前实现：

- `ConversationCompressor` 按消息数触发。
- 配置为 `trigger_messages=12`、保留最近 `6` 条、摘要上限 `900` 字符。
- 受短期记忆最大轮数影响，实际触发阈值会动态降低。
- 摘要由规则抽取目标、偏好、进展和问题。
- 每次请求根据当前 STM 重新生成，摘要没有作为独立版本持久化。

问题：

- 不是按模型 tokenizer 的真实 Token 触发。
- 长会话摘要无法跨进程稳定继承。
- 摘要之间缺少跨版本去重和事实冲突处理。
- 前后端没有 prompt/completion/cache token 和费用统计。

建议实现：

1. 新增 `conversation_summaries` 表：`user_id/session_id/version/covered_until/summary/token_count`。
2. 使用当前模型对应 tokenizer 估算输入 Token；没有 tokenizer 时才回退字符估算。
3. 达到上下文预算的 60%-70% 时异步生成滚动摘要。
4. 保留系统约束、最近 4-6 条消息、未完成任务和最新摘要。
5. 摘要写入前做实体/决策/待办去重，冲突以较新事实为准。
6. SSE 和 `/api/status` 增加 input/output/summary token、预计费用和压缩次数。

验收标准：

- 连续 40-60 轮对话后仍能准确回答早期明确目标。
- 服务重启后同一会话可以恢复滚动摘要。
- prompt Token 不随轮数线性无限增长。
- 代码、JSON、密钥和工具结果不会被错误写入摘要。

### P1-2 Skill 路由和生命周期升级

当前问题：

- 安装/启用状态保存在本机全局目录，多用户共用。
- 匹配主要依赖显式关键词，同义表达可能漏触发。
- 没有工具权限 manifest、版本依赖和 Skill 冲突处理。
- 浏览器中明确的“Agent 运行诊断”请求曾触发不必要的意图澄清，说明 Skill 命中与全局路由尚未完全协同。

建议实现：

1. 安装状态迁移 PostgreSQL，并增加 `user_id`。
2. 先做低成本关键词候选，再用 embedding 相似度生成最多 2 个候选 Skill。
3. 明确 Skill 名称或高置信度命中时，默认直接回答，不再弹澄清卡片。
4. manifest 增加版本、工具权限、网络需求、输入输出 schema 和冲突组。
5. 过程面板显示“为什么命中、读取了哪个版本、允许哪些工具”。
6. 增加同一问题启用/停用 Skill 的 A/B 输出和 trace 对比测试。

验收标准：

- 不同用户安装状态完全隔离。
- 同义表达可以命中，但无关问题不会误加载。
- 明确 Skill 请求不会被澄清路由拦截。
- 停用后下一轮 `skill_traces` 立即为空。

### P1-3 光学与科研公式展示

当前问题：

- Mermaid 和代码块可用，但没有 KaTeX/MathJax。
- 光学公式、矩阵、积分、上下标和长推导会显示原始 LaTeX。
- 公式没有编号、复制、溢出滚动和移动端布局。

建议实现：

1. 前端接入 KaTeX，支持行内 `$...$` 和块级 `$$...$$`。
2. 只对 Markdown 文本段解析公式，代码块保持原样。
3. 增加公式复制、横向滚动和渲染失败回退。
4. `optics-research` 明确输出：假设、符号表、推导、量纲检查、数值验证、实验方案。
5. 用 CPC、etendue、接受角、集光比和光线追迹构建 15-20 条金标题。

验收标准：

- 桌面和 390px 移动端公式不溢出、不遮挡。
- 原始 LaTeX 与代码块不会互相污染。
- 关键公式可复制，渲染失败时仍能阅读源码。

### P2-1 文档增量更新与索引一致性

当前已有脚本：

- `backfill_rag_metadata_tags.py`
- `backfill_milvus_embeddings.py`
- `backfill_neo4j_kg.py`
- `backfill_parent_content.py`
- `import_learning_docs.py`
- `import_benchmark_chunks.py`

待补能力：

- 不重新切片时更新 chunk metadata、标签和向量的正式 API。
- 文档版本变化后，PostgreSQL/Milvus/ES/Neo4j 的一致事务或补偿机制。
- 删除、失败重试、重复上传和 orphan index 清理。
- 前端展示“解析、切片、向量、BM25、图谱”每一步状态。

验收标准：

- 更新标签不会改变 chunk_id 和原始切片边界。
- 任一索引写入失败后可恢复，且不会留下新旧混合版本。
- 上传后查询能明确命中新版本，删除后四个存储均无残留。

### P2-2 延迟、Token 与费用可观测性

建议在每个 task trace 中持久化：

- route 决策耗时。
- query rewrite 耗时。
- Milvus、ES、Neo4j 分路耗时和候选数量。
- reranker 耗时和候选压缩比例。
- 首 token、完整生成耗时。
- prompt/completion/summary Token。
- 模型、联网、embedding 的估算费用。
- fallback、retry、timeout 和 cancellation 原因。

不要为了追求数字先删除 reranker 或缩小召回；应先测量，再根据质量门禁做优化。

### P2-3 生产安全与部署

当前仅适合可信本地环境，主要风险：

- CORS 默认 `*`。
- `AGI_AUTH_SECRET` 未配置时使用本地开发默认值。
- PostgreSQL/Neo4j 配置包含开发默认密码。
- guest 模式允许客户端提供 `user_id`，不能视为安全租户边界。
- 没有统一限流、配额、TLS、CSRF 和公网部署策略。
- Skill 状态和部分本地 artifact 不按用户隔离。

生产化前必须：

1. 强制配置随机 `AGI_AUTH_SECRET`。
2. 收紧 CORS origin，生产禁用任意 guest `user_id`。
3. 所有用户数据 API 必须从 token `sub` 获取 owner。
4. 更换数据库默认密码并使用 secret manager。
5. 增加 API/用户/工具三级限流和审计告警。
6. nginx/网关终止 TLS，限制上传大小和 MIME。
7. 禁止把宿主机 Docker socket 暴露给应用容器。

### P2-4 研究产物工作流

当前已经有一次可复现的 CPC 流程：资料入库 -> 三路检索 -> Docker 计算 -> trace -> Markdown 报告 -> 文档版本。

下一步可扩展：

- 公式推导产物卡片。
- CSV/JSON 参数扫描。
- PNG 曲线、光线追迹图和误差图。
- 实验配置与结果 manifest。
- 报告引用原文 chunk、代码版本、模型版本和运行时间。
- 一键重新执行和对比两次实验。

### P3 架构增强

这些不应抢在用户体验和可观测性前面：

- 真正可并发执行的通用 DAG scheduler。
- 多检索器/多模型 Race 首胜策略。
- 更完整的 Memory Graph 演化链。
- Kafka 审计查询与告警控制台。
- 将单文件前端拆成模块或现代构建工程。

只有真实场景证明能降低延迟、提高稳定性或减少维护成本时再做。

## 8. 新电脑迁移边界

### 8.1 Git 会带走的内容

- Python/FastAPI 源码。
- 单页客户端。
- Docker Compose。
- 四个 Skill 的内置目录定义和指令模板。
- benchmark 数据与冻结结果。
- 测试、smoke、release gate。
- 架构与验收文档。

### 8.2 Git 不会带走的内容

- `apps/python-agent/.env` 和所有 API Key。
- 本地 BGE-M3、reranker 模型权重和绝对路径。
- PostgreSQL、Milvus、ES、Neo4j、Kafka、MinIO 的 Docker volume。
- 当前已上传 PDF、Markdown 和个人简历文件。
- 已入库的 1,500 篇文档数据库状态和向量索引。
- `apps/python-agent/results/` 下的本地运行结果。
- `apps/python-agent/data/skillhub/` 下的安装状态。
- 本地 `docs/go_alignment_status.md`。

因此只 `git clone` 可以获得代码和 benchmark 文件，但不能获得当前机器已经运行好的知识库索引。

### 8.3 推荐迁移方式

如果另一台电脑只用于继续开发：

1. clone 仓库。
2. 安全地重新创建 `.env`。
3. 下载或复制 BGE-M3/reranker 模型。
4. 启动 Docker 基础设施。
5. 使用仓库脚本重新导入 benchmark 和个人资料。

如果必须保留当前所有用户数据：

1. PostgreSQL 使用 `pg_dump/pg_restore`。
2. Milvus/MinIO/etcd 使用官方备份方式或重新生成向量。
3. ES 通过 snapshot/restore 或重新导入。
4. Neo4j 使用 dump/load 或重新执行 KG backfill。
5. 单独复制用户上传原文件，并校验 document/chunk ID。

不要把 `.env`、API Key、数据库密码或个人简历直接提交 Git。

## 9. 新电脑启动步骤

```bash
git clone https://github.com/wara886/AGI-saber.git
cd AGI-saber/apps/python-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# 在 .env 中配置 MIMO/DeepSeek、Tavily、本地 embedding 路径等

docker compose up -d postgres elasticsearch etcd minio milvus kafka neo4j
python main.py
```

访问：

```text
http://127.0.0.1:8080
```

基础检查：

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/readyz
curl http://127.0.0.1:8080/api/status
```

如果 Milvus 显示维度不一致：

- 检查 `AGI_EMBEDDING_MODEL_PATH` 是否存在。
- 检查模型输出、`rag.rag_milvus_dim` 和 collection 是否都是 1024。
- 换模型维度后必须重建对应向量索引。

## 10. 常用验证命令

```bash
cd apps/python-agent

# 单元测试
.venv/bin/python -m pytest tests -q

# 客户端主路径
.venv/bin/python scripts/client_smoke.py \
  --base-url http://127.0.0.1:8080

# 任务失败、trace、replay、resume 和用户隔离
.venv/bin/python scripts/trace_recovery_smoke.py \
  --base-url http://127.0.0.1:8080

# 四个 Skill 的安装、命中、停用和恢复
.venv/bin/python scripts/skill_lifecycle_smoke.py \
  --base-url http://127.0.0.1:8080

# CPC 光学科研闭环
.venv/bin/python scripts/research_workflow_smoke.py \
  --base-url http://127.0.0.1:8080

# 完整产品验收，包含真实天气和 Tavily
.venv/bin/python scripts/release_acceptance.py \
  --base-url http://127.0.0.1:8080 \
  --include-external

# 总发布门禁
.venv/bin/python scripts/release_gate.py \
  --base-url http://127.0.0.1:8080 \
  --rag-quality
```

原则：每修一个问题先跑对应单测或 smoke，绿灯后再进入下一项，最后再跑总门禁。

## 11. 关键文件索引

| 文件 | 职责 |
| --- | --- |
| `apps/python-agent/main.py` | 服务启动入口 |
| `apps/python-agent/config/config.yaml` | 默认配置和 RAG/内存/沙箱参数 |
| `apps/python-agent/config/config.py` | 环境变量覆盖和配置装配 |
| `apps/python-agent/internal/handler/handler.py` | FastAPI、SSE、认证、状态和 API |
| `apps/python-agent/internal/agent/agent.py` | 主路由、chat/RAG/tool/multi-agent 和上下文流程 |
| `apps/python-agent/internal/agent/intent_router.py` | 规则意图分类 |
| `apps/python-agent/internal/agent/subagents.py` | research/writer/review |
| `apps/python-agent/internal/rag/rag.py` | Hybrid RAG、融合、准入和生成 |
| `apps/python-agent/internal/rag/meta_tags.py` | RAG 元标签规则 |
| `apps/python-agent/internal/rag/reranker.py` | 本地 reranker |
| `apps/python-agent/internal/rag/kg.py` | Neo4j KG 抽取和召回 |
| `apps/python-agent/internal/memory/conversation.py` | 当前规则式会话压缩 |
| `apps/python-agent/internal/memory/memory.py` | STM/LTM/偏好/生命周期 |
| `apps/python-agent/internal/memory/guard.py` | 记忆敏感信息防护 |
| `apps/python-agent/internal/runtime/runtime.py` | Runtime 状态、任务图和 snapshot |
| `apps/python-agent/internal/runtime/replanner.py` | retry/replan 决策 |
| `apps/python-agent/internal/sandbox/sandbox.py` | Docker/local/mock 和命令策略 |
| `apps/python-agent/internal/tools/tools.py` | 时间、天气、联网、文档、命令和 MCP |
| `apps/python-agent/internal/skills/skillhub.py` | 四个 Skill 的目录、安装和渐进加载 |
| `apps/python-agent/internal/promptctx/promptctx.py` | 结构化上下文预算与装配 |
| `apps/python-agent/internal/infra/infra.py` | PostgreSQL/Milvus/ES/Kafka/Neo4j 访问 |
| `apps/python-agent/frontend/index.html` | 当前完整 Web 客户端 |
| `apps/python-agent/tests/test_p0.py` | 主要回归测试集合 |
| `apps/python-agent/scripts/release_gate.py` | 本地发布权威门禁 |
| `docs/architecture.md` | 架构边界 |
| `docs/skillhub.md` | Skill 使用和安全边界 |
| `docs/research_workflow.md` | 光学科研闭环 |

## 12. 不要重复做或不要破坏的事项

- 不要为了“对齐”重写已经通过真实客户端验收的 Python 主链路。
- 不要恢复远端 `docs/go_alignment_status.md`，该文件只在原机器本地保留。
- 不要把 RAG benchmark 指标重新放回 README 首页。
- 不要删除 benchmark 工程；它仍是内部回归基础。
- 不要重新引入联网数字脚注或笼统“来源 1”。
- 不要让 RAG miss 恢复为拒答。
- 不要对代码、JSON、命令输出做二次摘要重写。
- 不要把用户明确选择的知识库、联网或工具模式重新交给模糊路由覆盖。
- 不要直接 clone 任意 Skill 后执行；维持白名单、目录隔离和 manifest 校验。
- 不要提交 `.env`、模型路径、个人文件、数据库导出或 API Key。
- 当前工作树可能存在未追踪 `.github/`，除非确认其来源和用途，不要自动提交或删除。

## 13. 推荐下一阶段执行顺序

### 阶段 A：多轮上下文与 Token

1. 为滚动摘要设计 PostgreSQL schema。
2. 加真实 Token 预算与模型 usage 解析。
3. 加跨摘要去重和冲突更新。
4. 前端显示每轮 Token/费用/压缩状态。
5. 构造 40-60 轮长对话回归。
6. 单独提交并推送。

### 阶段 B：Skill 深化

1. 修复明确 Skill 请求被意图澄清拦截。
2. 安装状态按 `user_id` 持久化。
3. 加语义候选和置信度。
4. 加权限/版本/冲突 manifest。
5. 做启用与停用 A/B 评测。
6. 单独提交并推送。

### 阶段 C：光学科研体验

1. KaTeX/LaTeX 渲染。
2. 公式、符号表、量纲、数值验证固定结构。
3. 沙箱生成 CSV/PNG/Markdown 产物。
4. 15-20 条光学问题与标答。
5. 桌面和移动端截图验收。
6. 单独提交并推送。

### 阶段 D：文档和可观测性

1. 增量更新四存储索引。
2. orphan 清理与失败补偿。
3. trace 加各阶段耗时、候选数、Token 和费用。
4. 用实际慢查询优化，不先拍脑袋删组件。
5. 单独提交并推送。

### 阶段 E：生产安全

1. CORS、JWT secret、guest 边界。
2. 密码、secret manager、限流和上传安全。
3. nginx/TLS 和部署 runbook。
4. 故障注入、备份恢复和安全回归。
5. 单独提交并推送。

## 14. 给新 Codex 的建议开场指令

新电脑 clone 并配置完成后，可以直接发送：

```text
先阅读仓库根目录 PROJECT_HANDOFF.md、README.md 和 docs/architecture.md。
不要重复修改已经通过 release_gate 的功能，也不要提交 .env、模型路径、个人文件或未确认的 .github 目录。
先运行 git status、健康检查和最小 smoke，确认环境差异。
然后从 PROJECT_HANDOFF.md 的 P1-1“持久化滚动摘要与真实 Token 管理”开始：
先检查现有实现和测试，给出最小数据模型与兼容迁移方案；逐步实现，每一步先单测，
再跑真实客户端长对话验收，绿灯后提交并推送。若发现文档与代码不一致，以代码和真实测试为准并更新交接文档。
```

## 15. 交付定义

后续每个阶段都应满足：

- 有明确用户问题和失败复现。
- 有代码级根因，不靠单独 prompt 猜测修复。
- 有最小单元测试。
- 有真实 API 或浏览器客户端验证。
- 不回退通用对话、RAG、联网、记忆、沙箱和 Skill 主路径。
- `git diff --check` 通过。
- 总门禁通过后再提交推送。
- 更新本交接文档中的完成度、已知问题和下一步。
