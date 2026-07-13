# SkillHub 使用与安全边界

SkillHub 通过渐进式披露给当前任务增加项目专用工作流。Skill 安装后保存为独立的
`SKILL.md`，只有已启用且命中当前问题时才进入模型上下文，不会每轮加载全部内容。

## 当前 Skill

| ID | 用途 | 触发示例 |
| --- | --- | --- |
| `optics-research` | 非成像光学、CPC、复杂公式、计算和仿真验证 | `检查 CPC 接受角和集光比公式` |
| `rag-quality-audit` | 定位语料、索引、召回、融合、重排、准入和生成问题 | `NDCG 下降但 HitRate 不变怎么查` |
| `agent-runtime-diagnostics` | 依据 SSE、trace、snapshot 和 ToolResult 诊断运行故障 | `取消后新任务仍被取消怎么查 trace` |
| `ml-experiment-design` | 设计数据切分、H100 训练、基线、消融和复现实验 | `设计 8 卡 H100 光学模型实验` |

四项均由 AGI-Saber 项目维护。普通代码默认 Python、答案结构和短答策略属于 Agent 的
基础能力，不再包装成低信息量 Skill。

## 使用方式

1. 打开客户端右上角“Skill 广场”。
2. 安装需要的 Skill，并保持启用。
3. 正常提问，不需要每轮手动选择。
4. 展开过程面板查看 Skill 名称、命中触发词和本地文件路径。
5. 不再需要时停用或卸载；卸载会删除本地 `SKILL.md` 和 manifest。

API 响应中的 `skill_traces` 是 Skill 是否真正加载的权威信号。例如：

```json
{
  "id": "optics-research",
  "matched_triggers": ["cpc", "接受角"],
  "path": ".../data/skillhub/skills/optics-research/SKILL.md",
  "content_chars": 932
}
```

## 渐进式披露

1. 广场始终只返回名称、描述、标签和触发词。
2. 安装时才把完整指令写入隔离目录，并保存 SHA-256 manifest。
3. 已安装且已启用的 Skill 只有命中 query 触发词时才读取。
4. 单次最多加载 2 个 Skill，每个向模型注入最多 1,800 字符。
5. 未命中、停用或卸载后，不占用该轮模型上下文。

## 能力边界

- Skill 是执行工作流，不是事实来源。动态事实走联网，私有资料走 RAG，数值计算按需走沙箱。
- Skill 可以要求 Agent 使用已有工具，但不会自动获得额外权限，也不能绕过工具风险策略。
- 当前安装状态是本机全局状态，多账号共用。公开多用户部署前应迁移到 PostgreSQL 并按
  `user_id` 隔离。
- 当前匹配依赖显式触发词，同义表达可能漏触发；后续可增加低成本语义候选层。
- 单轮同时命中多个 Skill 时最多加载 2 个；后续需要增加权限 manifest 和冲突检测。
- 代码保留了固定来源远程 `SKILL.md` 的下载校验能力，但当前广场不开放任意 URL 安装、
  Git clone、依赖安装或远程代码执行。

## API

```text
GET  /api/skills/marketplace
GET  /api/skills/installed
POST /api/skills/install    {"skill_id":"..."}
POST /api/skills/toggle     {"skill_id":"...","enabled":true}
POST /api/skills/uninstall  {"skill_id":"..."}
```

## 重复验证

```bash
cd apps/python-agent
.venv/bin/python scripts/skill_lifecycle_smoke.py \
  --base-url http://127.0.0.1:8080
```

脚本会依次安装四项 Skill、校验本地文件与 manifest、通过真实 `/api/chat` 检查
`skill_traces`、停用 Skill，并在退出前恢复原安装状态。结果保存在被 Git 忽略的
`apps/python-agent/results/skill_lifecycle_smoke.json`。
