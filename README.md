<div align="center">

<h1>格物 GeWu</h1>

<p><strong>个人研究 Agent 工作台</strong><br/>让专有知识、工具执行、长期记忆与科研交付进入同一条可追踪工作流</p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](apps/python-agent/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?style=flat-square&logo=fastapi&logoColor=white)](apps/python-agent/main.py)
[![Java](https://img.shields.io/badge/Java-21%2B-ED8B00?style=flat-square&logo=openjdk&logoColor=white)](apps/java-control-plane/)
[![Spring Boot](https://img.shields.io/badge/Spring_Boot-Control_Plane-6DB33F?style=flat-square&logo=springboot&logoColor=white)](apps/java-control-plane/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](apps/python-agent/docker-compose.yml)
[![GraphRAG](https://img.shields.io/badge/Hybrid_GraphRAG-Milvus_·_ES_·_Neo4j-6253E1?style=flat-square)](#项目亮点)
[![License](https://img.shields.io/badge/License-Apache--2.0-D22128?style=flat-square)](LICENSE)

[项目亮点](#项目亮点) · [快速开始](#快速开始) · [Skill 机制](#skill-机制) · [API 摘要](#api-摘要) · [许可证](#许可证)

</div>

![GeWu Architecture v1.0](assets/gewu-architecture-v1.png)

## 简介

格物（GeWu）是面向个人学习与科研的本地 Agent 工作台。它将 **Hybrid GraphRAG**、
**分层记忆**、**TaskGraph/DAG 运行时**、**工具与 Skill**、**多模态输入**和
**可交付产物**整合到统一客户端中：既能基于专有资料给出带来源回答，也能执行联网检索、
沙箱任务和论文工作流，并通过 trace、snapshot、replay 与 resume 保留长任务状态。

Python Runtime 位于 `apps/python-agent/`，负责模型、RAG、工具、Skill 和原有 Agent
工作流；Java Control Plane 位于 `apps/java-control-plane/`，负责入口代理、认证兼容、
Java-owned Run 编排及运行状态持久化。前端采用原生客户端主链与 Vue 3 + Pinia 渐进式
组件，由 Python 服务托管。启动后访问 `http://127.0.0.1:8080`。

![AI-GeWu 客户端](assets/client-desktop.jpg)

## 项目亮点

| 能力 | 实现 |
| --- | --- |
| Hybrid GraphRAG | Milvus Dense、Elasticsearch BM25、Neo4j 图召回，经 RRF、metadata 增强与 reranker 融合；无证据时明确回退 |
| 分层记忆 | 短期会话、滚动摘要、长期语义记忆与用户偏好，按 owner 隔离并支持 TTL、去重和演化 |
| 可恢复 Agent Runtime | TaskGraph/DAG、受限并行、First-success-wins、trace、snapshot、replay、resume、cancel 与 replan |
| Java + Python 双栈 | Spring Boot 控制面代理原有 API，并以 Single Writer 边界运行 Java-owned `simple_analysis` canary；Python 保留模型、RAG 与工具能力 |
| 科研 Skill | 每日筛选非成像光学与 Agent 论文，去重下载、证据核验并生成含图表的 Word 日报 |
| 多模态与附件 | 图片理解、MP3/WAV 转写、短视频关键帧/音轨分析，以及代码、文本、PDF、Word、PPT、Excel 的轻量解析；多附件按来源隔离后综合 |
| 安全执行 | Docker 沙箱、网络隔离、只读根文件系统、能力移除、资源限制和 Kafka 审计 |

## 当前能力

- **免登录与账号体系**：默认可作为本地游客使用，也支持注册、登录和 JWT；登录后按
  用户隔离对话、长期记忆、偏好、取消信号和任务快照。
- **流式对话**：`/api/chat/stream` 使用 SSE 推送阶段、路由、任务图、工具、检索、
  token 和最终结果等结构化事件。
- **多模态与通用附件**：输入框可同时附加图片、MP3/WAV、短视频、代码、文本、PDF、
  Word、PPT 和 Excel。服务端先按文件分别解析并分配附件 ID，再按文件名和来源边界综合；
  图片、音频、视频时间线和多附件结论均保存为用户隔离、可下载的 Markdown 产物。
- **意图路由**：支持通用对话、知识库、联网搜索、直接工具、ReAct、学习计划和多
  Agent；只有意图确实不明确时才显示三个候选操作和自定义输入。
- **RAG 知识库**：支持 PDF、Markdown、文本上传；并行执行 Milvus 向量检索、
  Elasticsearch BM25 和 Neo4j 图召回，经过 RRF、上传/元标签增强、本地 reranker 和
  答案准入后生成带来源回答；知识库无证据时自动回退通用模型。
- **联网增强**：Tavily 结果按子问题拆分检索，过滤低可信社交媒体片段，动态问题增加
  双语实体和时效查询，最终回答保留可核验来源；供应商误判 high-risk 时自动重试。
- **记忆系统**：短期会话、自动上下文摘要、长期语义记忆和用户偏好；支持去重、合并、
  衰减、TTL、superseded 和隔离管理。
- **多 Agent**：`research_agent`、`writer_agent`、`review_agent` 负责检索、写作和
  审查，最终再由统一模型整理，避免把内部拼接结果直接展示给用户。
- **文档库**：支持版本化 Markdown 文档、读取、重新入库 RAG 和报告保存。
- **统一产物工作区**：聚合版本化文档、论文 Word/PDF、论文任务和沙箱执行记录；支持
  打开、下载、任务回放、类型筛选和搜索，相同沙箱结果自动折叠并保留执行次数。
- **工具系统**：内置时间、天气、联网搜索、知识库搜索、文档操作和受限命令执行，
  支持注册 HTTP MCP 工具。
- **Skill 广场**：提供论文前沿日报、科研选题、结构化文献综述和科研可视化四个
  项目专属 Skill，以及经过固定版本审计的 Superpowers 系统化调试 Skill；只在命中
  任务时渐进式加载对应 `SKILL.md`，GitHub 精选条目默认只提供来源链接。
- **可恢复运行时**：任务保存状态、步骤、图、工具结果和时间线；支持用户隔离的 trace、
  replay、状态恢复、取消、重试和失败后 replan；多工具 ReAct 与子 Agent 共用 TaskGraph，
  同层任务受限并行，等价来源可 First-success-wins 竞速。
- **沙箱执行**：Docker / local / mock 三种后端；Docker 模式启用网络隔离、只读根文件
  系统、能力移除、no-new-privileges 和 CPU/内存/PID/超时限制。
- **基础设施降级**：PostgreSQL、Milvus、Elasticsearch、Kafka、Neo4j 按连接状态
  降级，不会因为单个检索后端失效而让整个服务无法启动。
- **Java 控制面迁移**：Spring Boot 保持原 JWT 和匿名会话语义，透传 SSE 与关联 ID；
  新 `simple_analysis` 链路由 Java 独占写入 Run、Event、Checkpoint 和幂等记录，并调用
  Python 内部 AI 接口完成模型推理。

## Java 迁移进度

| 阶段 | 状态 | 已完成能力 |
| --- | --- | --- |
| M0 Baseline | 已完成 | OpenAPI、数据库、SSE、checkpoint 与迁移所有权基线冻结 |
| M1 Java Proxy | 已完成 | `/api/**` 反向代理、JWT/匿名会话兼容、SSE 流式转发、请求关联 ID |
| M2-A Shadow | 已完成 | 确定性 Java Graph、状态机、V1 checkpoint 校验与 V2 golden contract |
| M2-B/C Java-owned Runtime | 已完成 | `simple_analysis` 垂直链路、Flyway V2、Single Writer、SSE、幂等、取消与恢复 |
| M2-D Operational Gate | 已完成 | 单用户 canary、回滚开关、跨重启幂等、事件序列与 writer 归属验收 |
| M3 Reliability | 待进行 | Provider 超时/熔断、`OUTCOME_UNKNOWN` 对账、指标与 Trace 关联 |

当前 Java Runtime 只承接显式 canary 用户的 `simple_analysis`，其余既有 Agent 请求仍由
Python Runtime 处理。该分支是迁移和本地验收状态，不代表已经完成全量流量切换。

## 架构概览

```mermaid
flowchart TB
  User["用户 / 浏览器"] --> Web["单页客户端"]
  Web --> Java["Spring Boot Control Plane<br/>Proxy + Auth + Correlation"]
  Web --> API["FastAPI<br/>JWT + SSE + 静态前端"]
  Java -->|"原有 /api/**"| API
  Java -->|"Java-owned simple_analysis"| JavaRuntime["Java Runtime<br/>State + Events + Checkpoint"]
  JavaRuntime -->|"内部 AI 调用"| API
  JavaRuntime --> PG

  API --> Agent["UnifiedAgent"]
  Agent --> Router["意图与模式路由"]
  Router --> Chat["通用模型"]
  Router --> RAG["Hybrid RAG"]
  Router --> React["Tool / ReAct / Sub Agents"]

  RAG --> Milvus["Milvus Dense"]
  RAG --> ES["Elasticsearch BM25"]
  RAG --> Neo4j["Neo4j Graph Recall"]
  RAG --> PG["PostgreSQL Chunks"]

  React --> Tools["time / weather / web / MCP / docs"]
  React --> Sandbox["Docker Sandbox"]
  React --> SubAgents["research / writer / review"]

  Agent --> Memory["STM / Summary / LTM / Preferences"]
  Memory --> PG
  Agent --> Runtime["Snapshot / Trace / Replay / Resume"]
  Runtime --> PG
  API --> SkillHub["Curated SkillHub"]
  API --> Kafka["Kafka Audit"]
```

## 技术栈

| 层 | 技术与职责 |
| --- | --- |
| Experience | 原生客户端主链 · Vue 3 · Pinia · Vite · Markdown · KaTeX · Mermaid |
| Control Plane | Java 21+ · Spring Boot · WebFlux · Flyway · Actuator · SSE |
| Agent Runtime | Python 3.10+ · FastAPI · TaskGraph/DAG · Multi-Agent · Java deterministic graph |
| Retrieval | BGE-M3 · Milvus · Elasticsearch · Neo4j · RRF · Local Reranker |
| State & Delivery | PostgreSQL · 分层记忆 · Snapshot/Trace · Word/PDF · Kafka Audit |
| Tools & Security | Tavily · HTTP MCP · SkillHub · Docker Sandbox |
| Model API | OpenAI-compatible Chat Completions · MiMo · DeepSeek · Custom Provider |

## 快速开始

### 1. 准备环境

- Python 3.10+
- Docker Desktop / Docker Engine
- 可用的 OpenAI-compatible LLM API
- 可选：本地 BGE-M3 和 reranker 模型目录

### 2. 配置密钥

```bash
cd apps/python-agent
cp .env.example .env
```

编辑 `.env`，至少配置一个模型供应商：

```bash
MIMO_API_KEY=your-key
MIMO_BASE_URL=https://api.xiaomimimo.com/v1
MIMO_MODEL=mimo-v2.5
MIMO_VISION_MODEL=mimo-v2.5
MIMO_ASR_MODEL=mimo-v2.5-asr

# 或使用 DeepSeek
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# 仅限宿主机：Provider 账户只允许 Codex 官方客户端时
AGI_LLM_API_URL=https://provider.example/v1/chat/completions
AGI_LLM_API_KEY=your-key
AGI_LLM_MODEL=gpt-5.6-terra
AGI_LLM_PROVIDER=openai-compatible
AGI_LLM_TRANSPORT=codex-responses-cli
AGI_CODEX_CLI_PATH=/Applications/ChatGPT.app/Contents/Resources/codex
AGI_LLM_REASONING_EFFORT=medium

# 联网增强
TAVILY_API_KEY=your-key

# 本地向量模型
AGI_EMBEDDING_MODEL_PATH=/absolute/path/to/bge-m3

# 为本地基础设施生成各自独立的随机凭据；Compose 不提供公开默认密码
AGI_AUTH_SECRET=<random-secret-at-least-32-bytes>
AGI_PG_PASSWORD=<random-password>
AGI_NEO4J_PASSWORD=<random-password>
AGI_MINIO_ACCESS_KEY=<random-access-key>
AGI_MINIO_SECRET_KEY=<random-secret-key>
```

`codex-responses-cli` 会通过官方 Codex Responses 客户端调用模型，适用于仅允许
Codex 官方客户端的账户。Codex CLI 必须已使用与应用一致的凭据完成认证。该模式依赖
宿主机上的 Codex 可执行文件，不适用于当前 Docker 应用容器；普通兼容供应商继续使用
默认的 `chat-completions` transport。

### 3. 启动基础设施

推荐只让基础设施运行在 Docker，Python 进程在宿主机运行，这样每次命令调用都能使用
独立 Docker 沙箱：

```bash
./scripts/repro_env.sh up
```

Compose project name、volume 和 host port 均由本仓库配置，不再使用固定
`container_name`。如果本机已有一套服务占用默认端口，可并行启动一套完全独立的验收栈：

```bash
./scripts/repro_env.sh up isolated
```

会启动：

- PostgreSQL：`localhost:5432`
- Milvus：`localhost:19530`
- Elasticsearch：`localhost:9200`
- Kafka：`localhost:29092`
- Neo4j：`localhost:7474` / `localhost:7687`

### 4. 启动 Python 客户端

```bash
# macOS 自带 /usr/bin/python3 可能仍是 3.9；先确认是 Python 3.10+
python -VV
./scripts/repro_env.sh bootstrap
./scripts/repro_env.sh app
```

访问：

```text
http://127.0.0.1:8080
```

健康检查：

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/readyz
```

每个 HTTP 响应都会返回 `X-Request-ID` 和 `Server-Timing`。排查慢请求或服务错误时，
优先使用 Request ID 对照应用日志；服务不会在访问日志中记录查询参数、鉴权头或正文。

### 5. 运行统一发布门禁

```bash
cd apps/python-agent
.venv/bin/python scripts/release_gate.py

# 服务已启动时，再执行真实模型、恢复、Skill、研究工作流和客户端验收：
.venv/bin/python scripts/release_gate.py --base-url http://127.0.0.1:8080
```

离线门禁固定覆盖 Python 单测、Vue 测试与生产构建、构建产物同步检查和发布 Manifest。
本机存在被 Git 忽略的 `benchmarks/` 工作区时，还会运行 Agent Eval 并校验 RAG 数据及
结果哈希；GitHub Actions 调用同一脚本，避免本地与 CI 标准漂移。

### 6. 全容器启动

```bash
./scripts/repro_env.sh full
# 默认端口被占用时：
./scripts/repro_env.sh full isolated
```

应用容器已处于隔离边界内，因此命令工具默认使用受限 local 后端。不要为了嵌套 Docker
而把宿主机 Docker socket 挂载给应用容器。Skill、论文、多模态产物、文件工作区和日志写入
当前 Compose project 独立的 `app_data` volume，重建容器不会丢失。

## 使用流程

1. 打开 `http://127.0.0.1:8080`，可直接免登录使用；需要跨会话用户隔离时再注册登录。
2. 普通问题直接使用通用模型，不会因为知识库关闭而降低为规则回答。
3. 打开技术知识库后，问题优先使用内置技术文档和上传文件；明确的天气、时间、联网和
   命令请求仍走对应工具。
4. 打开联网增强后，动态问题会检索网页并展示来源；一个输入包含多个问题时会拆分检索。
5. 上传 PDF / Markdown / 文本后，可询问“总结刚上传的文档”并查看来源；较大的资料建议走
   技术知识库入库链路，以便切块、检索和引用。
6. Skill 安装并启用后，只有命中触发词时才渐进式加载，不需要用户每次手动选择。
7. 工具、沙箱、检索和多 Agent 的过程统一收进可折叠面板，最终答案单独展示。
8. 点击输入框左侧附件按钮可一次选择 1～5 个附件。直接提问会沿用最近的附件上下文；
   继续上传同名文件时按附件 ID 去重，不会把 PDF、PPT、代码和图片误标成同一种来源。
9. 图片交给视觉模型理解；MP3/WAV 生成转写；短视频提取受限关键帧和音轨后生成带时间
   位置的分析；代码、文本、PDF、Word、PPT、Excel 使用轻量本地解析器提取结构化证据。
10. 多附件先逐个解析，再进行一次跨文件综合；每项主张保留文件名和来源 ID。开启联网
    增强时，在附件综合完成后统一检索公开资料，避免每个文件重复搜索或互相污染。

附件限制为单文件 20 MB、每批最多 5 个且合计不超过 60 MB；会话最多保留最近 8 个有效
附件上下文。短视频支持 MP4/MOV/WebM/M4V，最长 5 分钟、最多抽取 6 个关键帧，需要本机
提供 `ffmpeg` 和 `ffprobe`。图片使用独立的 `MIMO_VISION_MODEL`（默认 `mimo-v2.5`，也可设为
`mimo-v2-omni`）；音频使用 `MIMO_ASR_MODEL`（默认 `mimo-v2.5-asr`）。服务端会校验文件
类型和签名，并将产物写入用户隔离目录 `apps/python-agent/data/multimodal/user-<hash>/`。
直接附件分析采用有界输入；复杂扫描 PDF、超长文档和需要跨页精细版面的任务应进入技术
知识库链路。处理器注册表保留后续媒体类型扩展点。

## Skill 机制

SkillHub 位于 `apps/python-agent/internal/skills/skillhub.py`。当前清单：

| Skill | 作用 | 典型触发词 | 来源 |
| --- | --- | --- | --- |
| 论文前沿日报 | 每日下载 2 篇非成像光学与 2 篇 Agent 开放论文，生成含证据表和图表的 Word | 使用论文下载 skill、运行论文日报、四篇前沿论文 | 本项目内置 |
| 科研选题与创新推演 | 把方向转成可证伪假设、创新点与最小实验 | 科研选题、创新点、研究假设 | 本项目内置 |
| 结构化文献综述 | 检索、筛选、去重并构建证据矩阵 | 文献综述、证据矩阵、研究空白 | 本项目内置 |
| 科研可视化 | 设计可发表图表、检查误导并规划图片排版 | 科研绘图、论文图表、图片排版 | 本项目内置 |
| Superpowers · 系统化调试 | 按复现、假设、验证和回归的闭环定位工程问题 | 系统化调试、排查这个 bug、systematic debugging | [obra/superpowers](https://github.com/obra/superpowers) 固定版本 |

论文日报完成后可点击“再下载 2 篇”，系统会分别补充 1 篇非成像光学和 1 篇 Agent
论文，并扫描当前用户的历史清单，避免重复下载或覆盖原日报。

Skill 广场中的大多数 GitHub 项目属于参考资源，点击后跳转其来源页，不代表已经下载安装到
本地。当前远程可安装例外只有经过白名单和固定 Commit 审计的 Superpowers 系统化调试：
安装过程只下载指定的 `SKILL.md`，不 clone 仓库、不安装依赖、不执行远程代码。加载顺序为
原始 Skill、AI-GeWu 全局适配层、可选专属适配层；适配层只补充本项目技术栈、安全边界与
证据规范，不会修改第三方 Skill 源文件，也不会授予额外工具权限。

调用链：

```mermaid
sequenceDiagram
  participant UI as Skill 广场
  participant API as /api/skills
  participant Hub as SkillHubService
  participant Disk as Skill 隔离目录
  participant Agent as UnifiedAgent
  participant LLM as LLM

  UI->>API: install / toggle
  API->>Hub: 校验白名单与 manifest
  Hub->>Disk: 保存 SKILL.md + SHA256
  Agent->>Hub: active_instructions(query)
  Hub-->>Agent: 最多 2 个命中 Skill
  Agent->>LLM: 业务上下文 + Skill 指令
  Agent-->>UI: answer + skill_traces
```

只有已安装、已启用且命中触发词的 Skill 才进入上下文，单次最多加载 2 个、每个最多
1,800 字符。安装时保存 SHA-256 manifest；`skill_traces` 记录命中项、触发词、本地路径、
内容长度和实际加载的适配层。Skill 不会获得额外工具权限，也不会绕过 RAG、联网或沙箱
安全边界。

## API 摘要

| Method | Path | 说明 |
| --- | --- | --- |
| `POST` | `/api/auth/register` | 注册并返回 token |
| `POST` | `/api/auth/login` | 登录并返回 token |
| `GET` | `/api/auth/me` | 当前登录用户 |
| `POST` | `/api/chat` | 同步对话 |
| `POST` | `/api/chat/stream` | SSE 流式对话 |
| `POST` | `/api/chat/cancel` | 取消当前用户任务 |
| `POST` | `/api/upload` | 上传文件并写入 RAG |
| `POST` | `/api/multimodal/analyze` | 分析单个图片、音频、视频或文档附件 |
| `POST` | `/api/multimodal/analyze-batch` | 分别解析并综合 1～5 个附件 |
| `GET` | `/api/multimodal/artifacts/{id}` | 下载当前用户的多模态 Markdown 产物 |
| `POST` | `/api/rag/query` | 直接 RAG 查询与诊断 |
| `GET/POST` | `/api/documents` | 文档库列表与写入 |
| `GET` | `/api/documents/{id}` | 获取文档最新版本 |
| `POST` | `/api/documents/{id}/ingest` | 文档重新入库 RAG |
| `GET` | `/api/artifacts` | 当前用户的文档、报告和沙箱产物 |
| `GET` | `/api/memory` | 当前用户记忆快照 |
| `GET` | `/api/memory/quarantined` | 被隔离记忆 |
| `POST` | `/api/memory/quarantine` | 隔离长期记忆 |
| `GET` | `/api/tools` | 工具清单与可用状态 |
| `POST` | `/api/tools/mcp` | 注册 HTTP MCP 工具 |
| `GET` | `/api/skills/marketplace` | Skill 广场 |
| `GET` | `/api/skills/installed` | 已安装 Skill |
| `POST` | `/api/skills/install` | 安装白名单 Skill |
| `POST` | `/api/skills/toggle` | 启用或停用 Skill |
| `POST` | `/api/skills/uninstall` | 卸载并删除本地文件 |
| `GET` | `/api/snapshots` | 用户任务快照 |
| `GET` | `/api/tasks/{id}/trace` | 用户任务轨迹 |
| `POST` | `/api/snapshots/{id}/replay` | 回放任务时间线 |
| `POST` | `/api/snapshots/{id}/resume` | 从快照恢复 |
| `GET` | `/api/status` | 模型、RAG、基础设施和沙箱状态 |

SSE 事件主要包括：`start`、`stage`、`route`、`memory`、`graph_ready`、
`node_start`、`step`、`node_done`、`replan`、`tool_call`、`rag_result`、
`rag_diagnostics`、`token`、`final` 和 `done`。

## 目录结构

```text
.
├── apps/python-agent/
│   ├── main.py                  # FastAPI 启动入口
│   ├── config/                  # YAML 与环境变量配置
│   ├── frontend/                # 单页客户端与构建后的 Vue 工具组件
│   │   └── vue-tools/           # Vue 3 + Pinia 渐进迁移源码
│   ├── internal/
│   │   ├── agent/               # 路由、ReAct、多 Agent、运行时编排
│   │   ├── rag/                 # 三路检索、RRF、reranker、准入
│   │   ├── memory/              # STM、摘要、LTM、偏好、生命周期
│   │   ├── sandbox/             # Docker/local/mock 和风险策略
│   │   ├── skills/              # SkillHub 生命周期
│   │   ├── tools/               # 时间、天气、联网、MCP、命令
│   │   ├── infra/               # PostgreSQL、Milvus、ES、Kafka、Neo4j
│   │   └── handler/             # FastAPI 路由和 SSE 协议
│   ├── scripts/                 # 导入、smoke、发布门禁
│   └── docker-compose.yml       # 本地基础设施与应用容器
├── apps/java-control-plane/     # Spring Boot 入口代理与 Java-owned Runtime
├── contracts/                   # OpenAPI、DB、SSE、checkpoint 与迁移契约
└── benchmarks/                  # 本地 RAG 与 Agent 评测工作区（Git 忽略）
```

## 数据与持久化

- PostgreSQL：用户、聊天历史、长期记忆、偏好、RAG chunks、版本化文档和任务快照。
- Milvus：BGE-M3 向量索引。
- Elasticsearch：BM25 关键词索引。
- Neo4j：技术知识图谱和图召回。
- Kafka：结构化审计事件。
- 本地 Skill 目录：安装状态、`SKILL.md` 和 SHA-256 manifest，不提交 Git。

## 配置重点

| 配置 | 说明 |
| --- | --- |
| `llm.timeout_s` | 通用模型超时，当前 200 秒 |
| `embedding.model_path` | 本地 BGE-M3 绝对路径 |
| `rag.rag_milvus_dim` | Milvus 维度，必须与 embedding 输出一致 |
| `rag.reranker_model_path` | 本地 reranker 路径 |
| `rag.search_timeout_ms` | 三路检索超时 |
| `rag.generation_timeout_ms` | RAG 最终生成超时 |
| `memory.conversation_summary` | 多轮对话自动摘要阈值和保留轮数 |
| `sandbox.backend` | `docker` / `local` / `mock` |
| `search.api_key` | Tavily 联网增强密钥 |
| `server.port` | 服务端口，默认 `8080` |

## 部署说明

- 开发环境可由 FastAPI 直接托管前端。
- 生产环境建议由 nginx 托管静态文件并反向代理 `/api`、`/healthz`、`/readyz`。
- 生产环境必须限制 CORS，当前默认 `*` 只适合本地开发。
- 不要提交 API Key、个人模型路径或安装后的 Skill 文件。
- 不要把宿主机 Docker socket 直接暴露给应用容器。
- PostgreSQL、Neo4j 和 MinIO 示例密码只用于本地开发，生产必须更换。

## 常见问题

**打开 `frontend/index.html` 后接口不可用？**

不要用 `file://` 打开。启动 `python main.py` 后访问 `http://127.0.0.1:8080`。

**联网增强出现混答或英文 high-risk？**

当前版本会拆分复合问题、禁用 Tavily 自动摘要、过滤低可信社交结果，并对模型误拒绝
重试。若没有权威来源，会明确表示无法确认，而不是猜测。

**Skill 安装后为什么没有调用？**

Skill 必须处于启用状态，且 query 命中其触发词。最终响应中的 `skill_traces` 和过程面板
会显示是否加载；未命中时不会把整份 Skill 塞进上下文。

**Milvus 报维度错误？**

确认 `rag.rag_milvus_dim`、embedding 模型输出和现有 collection 维度一致。更换向量模型
维度后需要重建对应索引。

**知识库没有内容时为什么仍能回答？**

这是产品设计：知识库没有直接证据时使用通用模型回答，并在诊断中标记来源；不会伪装成
知识库结论。

## 许可证

本项目采用 [Apache License 2.0](LICENSE) 开源许可证。
