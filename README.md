# AGI-saber

AI 时代的个人学习与科研智能助手。

后端位于 `apps/python-agent/`，使用 Python、FastAPI 和 SSE，提供通用对话、
混合 RAG、记忆、工具、Skill、沙箱、文档库、任务快照和状态接口；前端是
`apps/python-agent/frontend/index.html`，由同一个 FastAPI 服务托管，启动后直接访问
`http://127.0.0.1:8080`。

![AGI-Saber 客户端](docs/assets/client-desktop.jpg)

## 当前能力

- **免登录与账号体系**：默认可作为本地游客使用，也支持注册、登录和 JWT；登录后按
  用户隔离对话、长期记忆、偏好、取消信号和任务快照。
- **流式对话**：`/api/chat/stream` 使用 SSE 推送阶段、路由、任务图、工具、检索、
  token 和最终结果等结构化事件。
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
- **工具系统**：内置时间、天气、联网搜索、知识库搜索、文档操作和受限命令执行，
  支持注册 HTTP MCP 工具。
- **Skill 广场**：内置 Python 代码风格和简洁技术回答 Skill；可安装两个固定 commit
  的 Anthropic 开源 Skill。Skill 只注入匹配到的 `SKILL.md`，不会执行仓库代码。
- **可恢复运行时**：任务保存状态、步骤、图、工具结果和时间线；支持用户隔离的 trace、
  replay、状态恢复、取消、重试和失败后 replan。
- **沙箱执行**：Docker / local / mock 三种后端；Docker 模式启用网络隔离、只读根文件
  系统、能力移除、no-new-privileges 和 CPU/内存/PID/超时限制。
- **基础设施降级**：PostgreSQL、Milvus、Elasticsearch、Kafka、Neo4j 按连接状态
  降级，不会因为单个检索后端失效而让整个服务无法启动。

> Python 版当前没有照搬 Go 版的 `RaceGroup` 首胜竞速调度和 Neo4j GraphMemory。
> 已实现任务图轨迹、恢复和知识图谱 RAG，但不会把尚未实现的内部深度写成已对齐功能。

## 架构概览

```mermaid
flowchart TB
  User["用户 / 浏览器"] --> Web["单页客户端"]
  Web --> API["FastAPI<br/>JWT + SSE + 静态前端"]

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

更详细的边界见 [架构文档](docs/architecture.md) 和
[Go 对齐状态](docs/go_alignment_status.md)。

## 技术栈

- Backend：Python 3.10+、FastAPI、Uvicorn、Pydantic、requests。
- RAG：BAAI/bge-m3、本地 reranker、Milvus、Elasticsearch、Neo4j、PostgreSQL。
- Runtime：SSE、线程隔离、任务快照、Docker Sandbox、Kafka。
- Frontend：原生 HTML / CSS / JavaScript、Markdown、代码高亮、Mermaid。
- LLM API：OpenAI-compatible Chat Completions，当前支持 MiMo、DeepSeek 或自定义服务。
- Evaluation：Golden Queries、NDCG / Recall / HitRate、49 题产品 RAG 门禁和真实客户端验收。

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

# 或使用 DeepSeek
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# 联网增强
TAVILY_API_KEY=your-key

# 本地向量模型
AGI_EMBEDDING_MODEL_PATH=/absolute/path/to/bge-m3
```

密钥和个人绝对路径只放在本地 `.env`，不要提交 Git。

### 3. 启动基础设施

推荐只让基础设施运行在 Docker，Python 进程在宿主机运行，这样每次命令调用都能使用
独立 Docker 沙箱：

```bash
docker compose up -d postgres elasticsearch etcd minio milvus kafka neo4j
```

会启动：

- PostgreSQL：`localhost:5432`
- Milvus：`localhost:19530`
- Elasticsearch：`localhost:9200`
- Kafka：`localhost:29092`
- Neo4j：`localhost:7474` / `localhost:7687`

### 4. 启动 Python 客户端

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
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

### 5. 全容器启动

```bash
docker compose up -d --build
```

应用容器已处于隔离边界内，因此命令工具默认使用受限 local 后端。不要为了嵌套 Docker
而把宿主机 Docker socket 挂载给应用容器。

## 常用命令

```bash
cd apps/python-agent

# 单元测试
.venv/bin/python -m pytest tests -q

# 快速客户端 smoke
.venv/bin/python scripts/client_smoke.py --base-url http://127.0.0.1:8080

# 完整发布门禁
.venv/bin/python scripts/release_gate.py \
  --base-url http://127.0.0.1:8080 \
  --rag-quality

# 光学科研闭环
.venv/bin/python scripts/research_workflow_smoke.py \
  --base-url http://127.0.0.1:8080

# 停止基础设施
docker compose down
```

## 使用流程

1. 打开 `http://127.0.0.1:8080`，可直接免登录使用；需要跨会话用户隔离时再注册登录。
2. 普通问题直接使用通用模型，不会因为知识库关闭而降低为规则回答。
3. 打开技术知识库后，问题优先使用内置技术文档和上传文件；明确的天气、时间、联网和
   命令请求仍走对应工具。
4. 打开联网增强后，动态问题会检索网页并展示来源；一个输入包含多个问题时会拆分检索。
5. 上传 PDF / Markdown / 文本后，可询问“总结刚上传的文档”并查看来源。
6. Skill 安装并启用后，只有命中触发词时才渐进式加载，不需要用户每次手动选择。
7. 工具、沙箱、检索和多 Agent 的过程统一收进可折叠面板，最终答案单独展示。

## Skill 机制

SkillHub 位于 `apps/python-agent/internal/skills/skillhub.py`。当前清单：

| Skill | 作用 | 典型触发词 | 来源 |
| --- | --- | --- | --- |
| Python Code Style | 未指定语言时默认 Python，保留代码块与结构 | 代码、算法、LeetCode、两数之和 | 本项目内置 |
| Concise Technical Answer | 技术概念默认短而直接 | 简洁、短一点、是什么、解释一下 | 本项目内置 |
| Anthropic Frontend Design | 界面设计、配色、布局和视觉自检 | 前端设计、UI设计、优化界面 | [Anthropic Skills](https://github.com/anthropics/skills/tree/main/skills/frontend-design) |
| Anthropic Doc Co-authoring | 上下文收集、分段共创、读者测试 | 写技术文档、PRD、RFC、设计文档 | [Anthropic Skills](https://github.com/anthropics/skills/tree/main/skills/doc-coauthoring) |

调用链：

```mermaid
sequenceDiagram
  participant UI as Skill 广场
  participant API as /api/skills
  participant Hub as SkillHubService
  participant Disk as isolated skill directory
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

边界说明：

- 远程 Skill 固定到 commit `9d2f1ae187231d8199c64b5b762e1bdf2244733d`。
- 只允许 `raw.githubusercontent.com/anthropics/skills`，单文件不超过 64 KB。
- 安装时验证 `SKILL.md`、保存 SHA-256；不会 clone 仓库，也不会执行代码。
- 只有已安装、已启用且命中触发词的 Skill 才进入上下文，单次最多加载 2 个、每个最多
  1,800 字符。
- `skill_traces` 会记录命中 Skill、触发词、本地路径和内容长度，便于确认是否真的调用。
- 停用后立即停止加载；卸载会同时删除状态和本地目录。

详细说明和验证命令见 [SkillHub 文档](docs/skillhub.md)。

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
| `POST` | `/api/rag/query` | 直接 RAG 查询与诊断 |
| `GET/POST` | `/api/documents` | 文档库列表与写入 |
| `GET` | `/api/documents/{id}` | 获取文档最新版本 |
| `POST` | `/api/documents/{id}/ingest` | 文档重新入库 RAG |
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
│   ├── frontend/                # 单页客户端
│   ├── internal/
│   │   ├── agent/               # 路由、ReAct、多 Agent、运行时编排
│   │   ├── rag/                 # 三路检索、RRF、reranker、准入
│   │   ├── memory/              # STM、摘要、LTM、偏好、生命周期
│   │   ├── sandbox/             # Docker/local/mock 和风险策略
│   │   ├── skills/              # SkillHub 生命周期
│   │   ├── tools/               # 时间、天气、联网、MCP、命令
│   │   ├── infra/               # PostgreSQL、Milvus、ES、Kafka、Neo4j
│   │   └── handler/             # FastAPI 路由和 SSE 协议
│   ├── scripts/                 # 导入、benchmark、smoke、发布门禁
│   └── docker-compose.yml       # 本地基础设施与应用容器
├── benchmarks/rag-benchmark/    # 1,500 文档与 Golden Queries
└── docs/                        # 架构、运行手册、质量策略、验收报告
```

## 数据与持久化

- PostgreSQL：用户、聊天历史、长期记忆、偏好、RAG chunks、版本化文档和任务快照。
- Milvus：BGE-M3 向量索引。
- Elasticsearch：BM25 关键词索引。
- Neo4j：技术知识图谱；Python 版当前不宣称已实现 Go GraphMemory。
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

## RAG 评测状态

不同层指标严格分开，不把离线检索结果写成客户端回答正确率：

| 范围 | 数据 | 结果 |
| --- | --- | --- |
| v2.19 离线 retrieval-only | 1,500 文档、18,307 chunks、150 queries | `NDCG@10=0.7246`、`Recall@10=0.6480`、`Hit@10=0.9800` |
| 当前线上产品检索 | 150 条真实 API query | `NDCG@10=0.6604`、`Recall@10=0.5640`、`Hit@10=0.9867` |
| 产品 RAG 体验门禁 | 49 条技术、越界和混合问题 | `49/49` 通过 |

详情见 [RAG 质量策略](docs/rag_quality_policy.md) 和
[Benchmark 报告](docs/benchmark_report.md)。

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

**GitHub Skill 会运行远程代码吗？**

不会。Python 版只下载固定 commit 的 `SKILL.md`，校验大小、格式和 SHA-256，不 clone
仓库、不安装依赖、不执行脚本。

**Milvus 报维度错误？**

确认 `rag.rag_milvus_dim`、embedding 模型输出和现有 collection 维度一致。更换向量模型
维度后需要重建对应索引。

**知识库没有内容时为什么仍能回答？**

这是产品设计：知识库没有直接证据时使用通用模型回答，并在诊断中标记来源；不会伪装成
知识库结论。

## 测试状态

当前发布门禁包括：

- 295 个 Python 单元测试。
- 客户端 smoke、任务 trace/recovery、Skill 生命周期和光学科研闭环。
- 49 条产品 RAG 体验题。
- 8 条完整用户验收路径。

```bash
cd apps/python-agent
.venv/bin/python scripts/release_gate.py \
  --base-url http://127.0.0.1:8080 \
  --rag-quality
```

## 许可证

仓库当前未声明开源许可证。对外发布或商用前请先补充 `LICENSE`。
