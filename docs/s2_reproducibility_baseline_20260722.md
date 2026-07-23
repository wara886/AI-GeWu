# AGI-Saber 1.x S2 可复现环境基线

日期：2026-07-22
分支：`stabilize/1.x-retrieval-skill`
起始提交：`c309985`
状态：**已完成。2026-07-23 接入 OpenAI-compatible `gpt-5.6-terra`（reasoning effort `medium`）后，完整发布门禁取得 `RELEASE_GATE_OK`。**

## 1. 边界

- 本轮没有提交或推送代码，所有结果对应当前未提交工作树。
- 没有停止、重命名或删除旧仓库 `final` Compose 项目的容器和数据卷。
- 干净环境使用独立 Compose project、端口、数据库、向量库、图数据库、Skill、论文、工作区和日志目录。
- 历史 `default_user` 数据没有擅自迁移给 `war`：缺少可靠的所有权证明，因此保持隔离和不可访问，避免错误归属；这不是当前匿名会话的数据源。
- “代码/环境可复现”与“外部付费模型可调用”分别判定；HTTP 402 不能被记录成代码门禁通过。

## 2. 环境指纹

| 项目 | 值 |
|---|---|
| Python | 3.10.9；脚本拒绝低于 3.10 的解释器 |
| Node.js | v22.18.0 |
| Docker | 29.5.3 |
| Docker Compose | v5.1.4 |
| 主环境 | 原有服务端口，客户端 `http://127.0.0.1:8080` |
| 隔离环境 | 首轮 `agi-saber-1x-s2`；第二轮新 project/volume 为 `agi-saber-1x-s2b` |
| Docker 镜像 | `agi-saber-s2:local`；496,254,253 bytes（约 473 MiB）；Torch 2.5.1，CUDA false |
| 依赖锁 SHA-256 | `18f7465a020755b374b689c6cbe1668cf04b598da973975bd571eb79a1e28a65` |
| Compose SHA-256 | `d9dc360aae6c96c89960b9509678ccee6a26e034a1ae84f0cc936c6c84df7379` |
| 恢复脚本 SHA-256 | `822739e531686b89cfefffb3e3bef768eb7e60c3abed44b891280cf721574032` |
| Dockerfile SHA-256 | `46d373cdff854576062f7b3adfd4577ab59d148cdaea4b7d52273433961e9214` |

首轮隔离端口：PostgreSQL `55432`、Elasticsearch `59200`、Milvus `59530/59091`、Kafka `59092`、Neo4j `57474/57687`、应用 `58080`。

## 3. 从零恢复中发现并修复的问题

1. Compose 原先使用固定 `container_name`，会与旧仓库的 `final` 项目冲突；现改为 project-scoped service/volume 命名并支持端口参数化。
2. 独立 MinIO 使用新凭据后，Milvus 因未收到相同 access key 启动后 panic；现显式传入 `MINIO_ACCESS_KEY_ID` 与 `MINIO_SECRET_ACCESS_KEY`。
3. 系统 `/usr/bin/python3` 为 3.9.6，无法稳定安装当前 PyMuPDF；恢复脚本现前置拒绝 Python 3.10 以下版本。
4. `torch>=2.2` 在新解析中升级到 2.13，并在 Linux 镜像中引入 CUDA 13 重型依赖；现固定 `torch==2.5.1` 与匹配的 `sympy==1.13.1`。
5. `PyPDF2` 已替换为 `pypdf`；对 `pymilvus` 依赖内部已知的 `pkg_resources/environs` 导入警告做窄范围隔离，不屏蔽项目自身警告。
6. 旧 release acceptance 使用匿名写入、遗留测试账户并依赖有数据的知识库；现改为临时认证 tenant、独立 fallback 会话和 `finally` 清理。
7. Agent 启动曾装配永久 `default_user` 的 287 条长期记忆和 6 项偏好；现使用不持久化匿名 bootstrap，不读取遗留记忆。
8. 匿名客户端初始化仍请求 snapshots、artifacts 和 background tasks，产生 401；snapshots 还会把 401 包装为 500。四个 Store 已按认证状态跳过私有请求，后端保留原始 HTTPException。
9. 科学公式遇到孤立 `$` 或仅公式的单美元段落时退化为源码。Markdown 规范化与公式块提升已补齐，真实 CPC 回答已渲染为 KaTeX。
10. 官方技术文档搜索只保留中文原问，容易命中错误页。现从原查询生成保留代码标识符的官方文档 query 变体，并统一融合排序；不是针对 FastAPI 单题硬编码答案。
11. MiMo 余额不足时 release gate 会重复发起必败请求。现对 401/402/403 打开 60 秒终止型熔断，并在昂贵门禁前做供应商 preflight，避免请求风暴和无效等待。
12. 新兼容供应商的非流式推理请求会在边缘网关约 30 秒返回 HTTP 524。配置 reasoning effort 后，普通 `chat()` 改为内部聚合 SSE 流，严格 JSON 调用仍保留非流式语义；真实长回答不再被网关提前终止。
13. 上下文学习计划偶尔把 `K8s` 同义改写为 `Kubernetes`，导致严格验收误判为主题丢失。现统一保留继承自上一轮的原始学习主题，不针对具体技术词硬编码。

## 4. 已通过门禁

| 门禁 | 结果 |
|---|---|
| 空 Python 3.10 环境安装依赖锁 | 通过；Torch 2.5.1，CUDA false |
| Python 全量测试 | `591 passed` |
| Vue 测试 / production build | `6/6` / 通过 |
| 两个隔离 Compose project/volume 从零恢复 | 通过；依赖全 connected，`/readyz=200`，app data 重建后仍可读 |
| Sandbox | Docker available；network disabled；read-only rootfs |
| Client / cancel / trace-recovery | 通过；临时 tenant 均清理 |
| Skill lifecycle | `4/4`，167,461 ms；临时 tenant 已清理 |
| Research workflow | 通过；Milvus + ES、Docker 计算、trace、报告与清理均通过 |
| RAG 产品 gate | 主数据环境 `49/49` 通过 |
| 密钥与本地产物扫描 | 无真实密钥；命中仅为脱敏器回归样本和运行时 DSN 拼接；本地产物进入 Git 数为 0 |
| 工作树 | `git diff --check` 通过 |
| OpenAI-compatible 模型 | `gpt-5.6-terra`，reasoning effort `medium`；models、chat、responses 与 SSE 预检通过 |

研究工作流的数值复核为：接收半角 10°、20°、30° 时，理想 `Cmax` 分别为 33.1634、8.5486、4.0000。

## 5. 真实客户端黑盒结果

| 场景 | 结果 |
|---|---|
| 匿名与 `war` 隔离 | 匿名不显示私有文档、会话、任务、Skill 和产物；登录 `war` 只显示自己的数据 |
| 匿名后台请求 | 不再调用私有 snapshots/artifacts/tasks 接口；无 401/500 噪声 |
| CPC RAG + 公式 | 命中知识库/GraphRAG；DOM 中 1 个 KaTeX 公式块、1 个复制按钮、0 个孤立 `$` 段落 |
| 官方文档联网 | FastAPI `Depends` 返回官方 dependencies reference/tutorial，并可点击溯源 |
| Skill 自然语言 | “预演论文下载 skill……”直接命中，无需 `$paper-daily-digest`；dry-run 不联网、不下载并列出预期产物 |
| 浏览器控制台 | 匿名窗口与 `war` 窗口 warning/error 均为 0 |

## 6. 最终发布门禁（2026-07-23）

接入经过预检的 OpenAI-compatible 供应商后，最终完整门禁结果为：Python `591 passed`、trace/recovery 通过、Skill lifecycle `4/4`、research workflow 通过、RAG 产品 gate `49/49`、release acceptance `8/8`，最终输出 `RELEASE_GATE_OK`。

release acceptance 覆盖 dependencies、generic chat、上下文学习意图、RAG 无证据通用模型回退、上传文档 RAG、用户记忆隔离、多 Agent 和 Skill catalog。S2 的外部供应商阻塞已解除，可以按总计划进入 S3；不代表 S3 评测集、论文长期稳定性或 2.0 能力已经完成。

## 7. 产物

- `apps/python-agent/results/release_acceptance.json`
- `apps/python-agent/results/trace_recovery_smoke.json`
- `apps/python-agent/results/research_workflow_smoke.json`
- `apps/python-agent/results/cpc_research_report.md`
- `apps/python-agent/results/skill_lifecycle_smoke.json`
- `apps/python-agent/results/user_experience_rag_eval.json`

以上为本地验收产物，不纳入公开仓库。用户确认前不提交、不推送。
