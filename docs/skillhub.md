# SkillHub 使用与安全边界

SkillHub 通过渐进式披露给当前任务增加专用指令。它不是任意 Git clone、依赖安装或
插件代码执行系统。

## 当前 Skill

| ID | 用途 | 触发示例 | 类型 |
| --- | --- | --- | --- |
| `python-style` | 代码题默认使用 Python，保留代码块和复杂度 | 两数之和、写一个函数、算法 | 本地内置 |
| `concise-answer` | 普通技术概念短答 | 简洁解释、直接说、是什么 | 本地内置 |
| `anthropic-frontend-design` | 前端主题、布局、配色和视觉自检 | 优化界面、UI设计、视觉改版 | 固定 commit 的 GitHub Skill |
| `anthropic-doc-coauthoring` | 上下文收集、分段共创和读者测试 | 写 RFC、设计文档、技术方案 | 固定 commit 的 GitHub Skill |

当前本机已安装并启用 `python-style` 和 `anthropic-frontend-design`。安装状态位于被 Git
忽略的 `apps/python-agent/data/skillhub/`，不会推送到远端仓库。

## 使用方式

1. 打开客户端右上角“Skill 广场”。
2. 点击“安装”；GitHub Skill 会下载并校验对应 `SKILL.md`。
3. 保持“启用”状态。
4. 正常提问，不需要手动选择 Skill。例如：
   - `用 Python 解两数之和，并说明复杂度。`
   - `帮我优化这个 Agent 工作台的界面设计。`
   - `帮我写一份任务追踪接口 RFC。`
5. 展开回答的过程面板，查看 Skill 名称、命中触发词和本地文件路径。
6. 不再需要时可停用；卸载会同时删除状态和本地文件。

最终 API 响应中的 `skill_traces` 是判断 Skill 是否真正生效的权威信号，而不是仅看回答
风格猜测。

## 生命周期

1. 广场只暴露白名单中的 Skill ID。
2. 远程 Skill 固定到 commit `9d2f1ae187231d8199c64b5b762e1bdf2244733d`。
3. 只允许从 `raw.githubusercontent.com/anthropics/skills` 下载 `SKILL.md`。
4. 文件上限 64 KB，安装时验证格式并保存 SHA-256 manifest。
5. 已安装且已启用的 Skill 只有命中当前 query 触发词时才加载。
6. 单次最多加载 2 个 Skill；Agent 当前为每个 Skill 注入最多 1,800 字符。
7. 响应返回 Skill ID、命中触发词、本地路径和原始内容长度。
8. 停用立即停止加载；卸载同时删除注册状态和 Skill 目录。

## 已验证的开源 Skill

| Skill | GitHub | SHA-256 |
| --- | --- | --- |
| Anthropic Frontend Design | [frontend-design](https://github.com/anthropics/skills/tree/main/skills/frontend-design) | `1608ea77fbb6fc30d13a97d12cfa8ebf31358d40f0dd97beed24829d6b3f45dd` |
| Anthropic Doc Co-authoring | [doc-coauthoring](https://github.com/anthropics/skills/tree/main/skills/doc-coauthoring) | `2e47d78846faeea4a56e9809c52700087a15a2155a3f293a3efbaded81398ef4` |

## API

```text
GET  /api/skills/marketplace
GET  /api/skills/installed
POST /api/skills/install    {"skill_id":"..."}
POST /api/skills/toggle     {"skill_id":"...","enabled":true}
POST /api/skills/uninstall  {"skill_id":"..."}
```

## 注意点

- Skill 是任务指令，不是事实来源；动态事实仍应走联网，私有资料仍应走 RAG。
- Skill 可能改变输出结构，因此不要安装来源不明、范围过宽或与系统规则冲突的指令。
- 当前匹配是显式触发词，不是 embedding 或 LLM 语义路由；同义表达可能不命中。
- 当前 `installed.json` 是本机全局状态，多账号共用同一组已安装 Skill。公开多用户部署前应
  将安装/启用状态迁移到 PostgreSQL 并按 `user_id` 隔离。
- 目前只加载 `SKILL.md`，不会执行 Skill 仓库中的脚本、MCP 服务或依赖声明。

## 后续优化优先级

1. `P0`：Skill 安装状态按用户隔离，保留游客的本机默认集合。
2. `P1`：规则候选 + embedding/LLM 低置信度判定，减少同义问法漏触发。
3. `P1`：在广场展示最近命中次数、最后命中时间和最近一次 trace。
4. `P2`：增加 Skill 权限 manifest，显式声明是否需要联网、RAG、文档或沙箱。
5. `P2`：增加冲突检测，避免多个 Skill 对语言、长度和格式给出相反要求。

## 重复验证

```bash
cd apps/python-agent
.venv/bin/python scripts/skill_lifecycle_smoke.py \
  --base-url http://127.0.0.1:8080
```

脚本会记录初始状态，真实执行安装、启用、命中、停用和卸载，并在退出前恢复原状态。
