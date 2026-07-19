# SkillHub 使用与安全边界

SkillHub 通过渐进式披露给当前任务增加项目专用工作流。Skill 安装后会复制完整 bundle
（`SKILL.md`、`scripts/`、`references/` 和 `agents/openai.yaml`），只有当前用户已启用且命中
问题时才读取指令。

## 内置 Skill

| ID | 用途 | 触发示例 |
| --- | --- | --- |
| `paper-daily-digest` | 每日筛选 2 篇非成像光学与 2 篇 Agent 论文，下载合法开放 PDF 并生成 Word 综述 | `论文日报`、`使用论文下载 Skill`、`今日四篇论文`、`$paper-daily-digest` |
| `scientific-brainstorming` | 从问题、约束和证据出发生成可证伪研究假设 | `科研头脑风暴`、`创新点推演` |
| `literature-review` | 检索、筛选、建立证据矩阵并写结构化综述 | `文献综述`、`证据矩阵` |
| `scientific-visualization` | 设计可发表、可复现、无误导的科研图表 | `科研绘图`、`论文图片排版` |

三个科研通用 Skill 根据用户在小红书页面中打开的热门清单选入，并按本项目安全边界
重新编写。多数热门项目只展示在“GitHub 精选”中；当前例外是经过固定 Commit 审计的
`Superpowers · 系统化调试`，它只下载原始 `SKILL.md`，不 clone 仓库、不安装依赖，也不执行远程代码。

## 论文日报工作流

该任务由 AI-Saber 自己执行，不是 Codex 自动化。安装或启用 Skill 不会下载论文；只有点击
“运行今日”、调用 AI-Saber 的 `execute` API，或用户明确开启 AI-Saber 每日计划时才会真正
运行。每日计划默认关闭，启动 Codex 或打开 AI-Saber 都不会隐式创建任务。

默认输出目录为 `apps/python-agent/papers/user-<hash>/tasks/<task-id>/YYYY-MM-DD/`，每次执行目录不可变：

日报完成后可点击“再下载 2 篇”，或输入“再下载两篇论文”。系统会新建增量任务，各补 1 篇非成像光学和 Agent 论文，并扫描该用户历史清单避免重复；原 4 篇日报及 Word 不会被覆盖。

1. `fetch_papers.py` 先查询 OpenAlex 开放获取记录，时间窗不足时从 14 天逐步放宽到一年。
2. 两个主题各选 2 篇，优先组合“1 篇最新前沿 + 1 篇同行评审正式论文”，并排除已标记撤稿记录；按 DOI、arXiv ID、规范化/近似标题和 URL 去重；Google Scholar 只用于人工发现和
   交叉核验，不自动绕过验证码或站点限制。
3. 检索前扫描当前用户历史 manifest，按 DOI、去版本 arXiv ID、标题、URL 和 SHA-256 排除已经
   下载过的论文；同日完整任务直接复用，部分任务只补缺失篇目，不重复联网下载。
4. 只下载明确可公开获取的 PDF，以 SHA-256 内容寻址命名，保存来源 URL、许可证和下载时间；最终目录清理掉
   不在本次 manifest 中的旧 PDF，始终只保留两个主题各两篇。
5. 阅读全文后填写 `digest.json`：页面文本、表格和可用 OCR，摘要、核心问题、创新点、方法、实验设置、基线、局限、复现
   要求、“这篇论文值得看的地方”，以及按指标、数值、基线和上下文联合核验的最终实验结果。
6. `build_digest_docx.py` 验证标准日报的四篇或增量日报的两篇，并确保两个主题数量相同，再生成
   A4 Word：封面、总览表、逐篇评述、结果表、合规插图与参考链接。没有明确结果时写“未报告”，禁止猜测。

图片只在许可证允许时嵌入；不允许转载的原图改用基于数值的重绘图或链接，图下注明来源和
许可证。Word 里的图片限制在 14 cm 宽，表格重复表头并保持单元格可读。
日报标题使用黑体一号，分节小标题使用黑体四号，中文正文使用宋体小四，英文和数字使用
Times New Roman 小四。图片以内嵌对象居中放置并限制最大宽高，可在 Word 中等比缩放，
不会使用容易漂移的浮动锚点。
没有足够核验数据时，Word 会明确写出未生成图表的原因。不同用户任务可并行，同一用户串行；
分析按用户和 PDF 内容哈希缓存。终态产物默认保留 30 天，可用 `AGI_PAPER_RETENTION_DAYS` 调整。

## 安装、触发与过程证据

1. 打开客户端右上角“Skill 广场”。
2. 安装需要的内置 Skill 并保持启用。
3. 正常提问或直接输入触发命令。
4. 展开过程面板查看命中原因、相似度、版本、权限和本地文件。
5. 不再需要时停用或卸载；停用后下一轮不会再注入，卸载会删除该用户本地 bundle。

## AI-Saber 适配层

适配层只在 Skill 已命中时加载，顺序为：原始 `SKILL.md` → `adapters/global.md` → 可选的
`adapters/<skill-id>.md`。后加载的适配层优先约束第三方 Skill 中的通用示例。

- `global.md` 提供项目真实技术栈、安全边界、证据要求和输出规范，所有已命中 Skill 共用。
- `superpowers.md` 将系统化调试映射到 FastAPI、PostgreSQL、Elasticsearch、Milvus、Neo4j、
  Kafka、`rag_consistency_jobs` 和现有测试，避免回答虚构 MySQL 或 `/var/log/app`。
- 全局层最多加载 900 字符，专属层最多加载 700 字符；未命中 Skill 时两者都不读取。
- `skill_traces.adapters` 记录实际加载的适配层、源文件、原始字符数和注入字符数。

`skill_traces` 是 Skill 是否真正加载的权威信号：

```json
{
  "id": "paper-daily-digest",
  "matched_triggers": ["论文日报"],
  "match_reason": "keyword",
  "match_score": 1.0,
  "version": "1.3.0",
  "permissions": ["network:open-access-metadata", "filesystem:papers"],
  "adapter_chars": 742,
  "adapters": [{"id":"global","loaded_chars":742}],
  "path": ".../data/skillhub/users/<user>/skills/paper-daily-digest/SKILL.md"
}
```

## 路由、隔离与安全

- 先匹配显式触发词和别名，无结果时才用 embedding 相似度补充候选；单轮最多加载 2 个。
- manifest 包含版本、权限、网络需求、输入输出 schema 和冲突组；同一冲突组只加载得分最高项。
- 安装与启用状态按 `user_id` 隔离。PostgreSQL 可用时持久化到 `user_skills`，否则退回按用户
  哈希目录保存。
- 明确 Skill 请求会先通过 Skill 路由，不再被低置信度意图澄清拦截。
- GitHub 广场默认只提供来源页，`installable=false`。远程可安装项必须固定 Commit、加入 URL 白名单、
  限制文件大小并通过 manifest 权限审核；当前 Superpowers 适配项仅有 `instructions:read`。
- Skill 是工作流，不是事实来源，也不会自动获得额外工具权限。动态事实仍需联网核验。

## API

API 会从认证 token 的 `sub` 解析 owner；本地 guest 模式也接受 `user_id` 查询参数：

```text
GET  /api/skills/marketplace?user_id=...
GET  /api/skills/installed?user_id=...
POST /api/skills/install?user_id=...    {"skill_id":"..."}
POST /api/skills/toggle?user_id=...     {"skill_id":"...","enabled":true}
POST /api/skills/uninstall?user_id=...  {"skill_id":"..."}
```

## 重复验证

```bash
cd apps/python-agent
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/skill_lifecycle_smoke.py --base-url http://127.0.0.1:8080
```

Lifecycle 脚本使用独立 `user_id`，依次验证四个内置 Skill 的安装、文件 bundle、命中、停用、
卸载和状态恢复。
