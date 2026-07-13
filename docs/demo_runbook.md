# 客户端端到端演示 Runbook

这个流程用于在本地模拟真实用户验证 AGI-saber 客户端，重点覆盖启动、状态检查、上传知识库、RAG 问答、工具调用、记忆和停止生成。

## 前置条件

- 本机已安装 Python 3.10+。
- 如需完整 RAG/上传体验，PostgreSQL、Elasticsearch、Milvus、Kafka、Neo4j 需要可用。推荐直接使用 `apps/python-agent/docker-compose.yml`。
- 如需真实模型回答，需要配置 LLM/Embedding 凭证或本地模型配置。不要提交密钥。
- 本地 BGE 等 embedding 模型路径可通过 `AGI_EMBEDDING_MODEL_PATH` 或本地未提交配置指定。

## 启动方式

### Docker 全量启动

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/apps/python-agent
docker compose up --build
```

服务启动后打开：

```text
http://127.0.0.1:8080
```

### Python 本地启动

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/apps/python-agent
cp .env.example .env
docker compose up -d postgres elasticsearch etcd minio milvus kafka neo4j
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

这是完整功能推荐路径：基础设施运行在 Docker，Python 进程运行在宿主机，
`exec_command` 每次调用独立的 Docker 沙箱。全量 `docker compose up --build`
也可启动客户端，但应用容器内的命令工具默认使用受限 local 后端，避免挂载宿主机
Docker socket。

## API 快检

启动后先跑这几个命令，确认服务、工具和取消接口可用：

```bash
curl -sS http://127.0.0.1:8080/health | python -m json.tool
curl -sS http://127.0.0.1:8080/api/status | python -m json.tool
curl -sS http://127.0.0.1:8080/api/tools | python -m json.tool
curl -sS -X POST http://127.0.0.1:8080/api/chat/cancel | python -m json.tool
```

通过标准：

- `/health` 返回 `status: ok`。
- `/api/status` 返回 `status: running`，并能看到 LLM、Embedding、RAG 配置和依赖服务状态。
- `/api/tools` 能列出当前可用工具。
- `/api/chat/cancel` 返回 `success: true`。

## 自动化客户端烟测

服务启动后可以跑一条可重复的客户端烟测，覆盖首页静态资源、状态、工具列表、
SSE 聊天、文档列表和停止生成入口：

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/apps/python-agent
python scripts/client_smoke.py --base-url http://127.0.0.1:8080
```

通过标准：输出 `CLIENT_SMOKE_OK`。脚本默认走沙箱 `exec_command` 工具路径，不触发普通 LLM 对话生成。

## 完整发布门禁

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/apps/python-agent
.venv/bin/python scripts/release_gate.py \
  --base-url http://127.0.0.1:8080 \
  --rag-quality
```

该命令覆盖编译、289 个单测、冻结 benchmark、客户端 smoke、trace/recovery、
Skill 生命周期、光学科研工作流、49 题 RAG 体验门禁和完整产品验收。

## 科研工作流验收

```bash
.venv/bin/python scripts/research_workflow_smoke.py \
  --base-url http://127.0.0.1:8080
```

通过标准：输出 `RESEARCH_WORKFLOW_OK`，报告可在技术文档库重新打开，临时入库
切片被清理，重复运行只增加报告版本。

## 用户演示路径

1. 打开客户端
   - 浏览器访问 `http://127.0.0.1:8080`。
   - 顶部运行状态不应提示文件预览模式。
   - 运行状态区域能展示模型、检索、图谱和上传优先状态。

2. 验证普通对话
   - 在输入框输入：`你好，简单介绍一下你能做什么`
   - 发送后应出现阶段提示和最终回答。
   - 页面不应卡死，输入框和发送按钮应恢复可用。

3. 验证上传知识库
   - 准备一个 `.txt`、`.md` 或 `.pdf` 文件。
   - 点击或拖拽到上传区域。
   - 上传成功后，文档列表应出现文件名和 chunk 数。
   - 如果返回“上传未写入知识库”，优先检查 PostgreSQL 和 Elasticsearch 是否可用。

4. 验证 RAG 问答
   - 打开知识库/RAG 模式。
   - 输入：`总结一下我刚上传的文档`
   - 回答应围绕上传文件内容，并展示检索/知识库相关阶段。
   - 如果有来源展示，应能看到上传文档标题或 `upload` 来源。

5. 验证工具调用
   - 输入：`现在几点？`
   - 或在工具区域选择时间类工具后发送问题。
   - 回答应包含工具执行结果，步骤里能看到工具调用痕迹。

6. 验证记忆
   - 输入：`我喜欢周杰伦的音乐`
   - 再输入：`给我推荐一首歌`
   - 回答应利用前一轮偏好，推荐方向应和周杰伦或相近音乐偏好相关。
   - 可用接口检查：

```bash
curl -sS http://127.0.0.1:8080/api/memory | python -m json.tool
```

7. 验证停止生成
   - 输入一个较长任务，例如：`详细写一份 3000 字的 Agent RAG 系统设计方案`
   - 生成过程中点击停止按钮。
   - 页面应停止继续追加内容，并保持可继续输入。
   - 接口应命中 `/api/chat/cancel`。

## 可选：导入正式 Benchmark 知识库

如果要验证 1,500 文档知识库：

```bash
cd /Users/yuan_dian/AI_project/AGI-saber-agent-platform/apps/python-agent
python scripts/import_benchmark_chunks.py
```

先小样本验证：

```bash
python scripts/import_benchmark_chunks.py --limit 100
```

Milvus 向量写入会生成 embedding，默认不开启；需要时显式执行：

```bash
python scripts/import_benchmark_chunks.py --with-embeddings
```

## 常见问题

- 如果直接用 `file://` 打开 `frontend/index.html`，上传和知识库接口不可用；请用 `http://127.0.0.1:8080`。
- 如果 RAG 没有结果，先检查 `/api/status` 里的 PostgreSQL、Elasticsearch、Milvus 状态。
- 如果 PDF 上传失败，确认 `PyPDF2` 已安装。
- 如果模型回答失败，确认 LLM provider、模型名和密钥配置正确。
- 如果上传后普通技术问题总是引用刚上传文件，检查 `rag_upload_boost` 配置和问题是否被判定为上传意图。
