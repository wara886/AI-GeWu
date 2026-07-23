# S0 工作树盘点与 1.x 冻结清单（2026-07-22）

## 结论

当前分支为 `stabilize/1.x-retrieval-skill`，盘点基线为 `c309985`，远端
`origin/main` 为 `e8567df`。本轮不提交、不推送，也不把 2.0、Agent Trial
或新的功能 PoC 混入 1.x 稳定性修复。

S0 的目的不是清空用户已有改动，而是冻结提交边界、确认本地产物不会进入
版本控制，并为 S1/S2 建立可复查的文件清单。

## A. 1.x 当前稳定性修复（保留并继续验证）

- `apps/python-agent/frontend/index.html`
- `apps/python-agent/frontend/assets/vue-tools/app.js`
- `apps/python-agent/frontend/vue-tools/src/api.js`
- `apps/python-agent/frontend/vue-tools/tests/api.test.js`
- `apps/python-agent/internal/agent/agent.py`
- `apps/python-agent/internal/skills/catalog/paper-daily-digest/scripts/fetch_papers.py`
- `apps/python-agent/internal/skills/paper_daily.py`
- `apps/python-agent/internal/tools/tools.py`
- `apps/python-agent/main.py`
- `apps/python-agent/tests/test_p0.py`
- `apps/python-agent/tests/test_paper_daily_dedup.py`
- `apps/python-agent/tests/test_product_regressions.py`
- `apps/python-agent/pytest.ini`
- `docs/platform_migration_plan.md`

这些文件包含此前已经开始的联网检索、论文 Skill、公式/客户端回归、后台任务
和日志稳定性改动。本轮只在原有改动上做最小增量，不覆盖、不回滚。

## B. 尚未获准接入主链的隔离 PoC

- `apps/python-agent/internal/agent/compound_intent.py`
- `apps/python-agent/tests/test_compound_intent.py`
- `apps/python-agent/internal/agent/__init__.py` 中与上述 PoC 相关的导出
- `benchmarks/agent-eval/` 在 S0-S2 期间为 `experimental/not-integrated`；S3.0 启动后，协议、Schema、只读校验器和请求单升级为正式评测控制面，但仍不接产品主链。其中 Claude 辅助 track 原有五个文件保持冻结：
  - `HANDOFF_TO_CODEX_20260722.md`
  - `docs/annotation_protocol.md`
  - `docs/llm_judge_spec.md`
  - `data/intent_adversarial_seed.jsonl`
  - `results/intent_adversarial_seed_gapmap.json`

隔离 Planner PoC 仍不接客户端，也不计入 S0-S2 的功能交付。上述 5 个 Claude
交接文件不原地修改、不混入正式成绩；30 条 seed 与 26 条同源数据都已用于开发，
永久保持 legacy tune，不能再转成 validation/final。S3.0 新增文件只定义候选、
双审、仲裁与冻结边界，不代表产品能力或正式评测成绩。

## C. 计划、审计与参考文档

- `docs/1x_stabilization_master_plan_20260722.md`
- `docs/agent_intent_and_eval_plan.md`
- `docs/client_capability_audit_20260722.md`
- `docs/research_assistant_fusion_plan.md`
- `docs/v1_stability_baseline.md`
- 本文件

## D. 本地产物与隐私数据（禁止提交）

- `.DS_Store`、`__pycache__/`、`.pytest_cache/`、虚拟环境和 `node_modules/`
- `apps/python-agent/data/skillhub/`
- `apps/python-agent/data/multimodal/`
- `apps/python-agent/papers/`
- 本地日志、上传文件、下载论文、Word 报告、任务状态和用户数据
- `.env`、API Key、Token、数据库密码和包含凭据的连接串

上述路径已由 `.gitignore` 覆盖。工作目录内存在的忽略文件属于本地运行残留，
不作为提交候选，也不在 S0 中用破坏性命令删除。

## 1.x 公共行为冻结

S0-S2 只允许稳定性、安全性和可复现性修复：

1. 匿名会话之间不得共享身份、记忆、历史、任务或 Skill 状态。
2. 登录用户只能访问自己的私有资源；请求体和 query 中的 `user_id` 不能覆盖
   Token 身份。
3. 匿名模式允许临时直接对话和只读公共能力，但不持久化长期记忆、任务、上传
   文档或用户级 Skill 状态。
4. 日志不得输出 API Key、Bearer Token、密码、完整带凭据 DSN 或用户偏好正文。
5. 测试和 smoke 使用独立临时租户；不得再污染 `default_user` 或真实用户。
6. S2 必须能从明确的依赖、Compose 项目名和环境变量说明复现服务。

## S0 检查记录

- `git diff --check`：通过。
- Git 跟踪文件中的高风险密钥模式扫描：未发现真实 API Key/私钥；
  `config.py` 命中的是运行时组装 PostgreSQL DSN 的代码，不是硬编码凭据。
- `.DS_Store`、缓存目录和虚拟环境：存在本地忽略文件，但没有进入待提交清单。
- 当前所有改动均已归入 A/B/C/D 四类；尚未提交或推送。
