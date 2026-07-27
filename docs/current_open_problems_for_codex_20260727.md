# 当前开放问题清单（交接 Codex 续做）

> 日期：2026-07-27
> 来源：无污染代理用户盲测（`claude_route_test` / owner 134，30 个自然客户端任务）+ 已有 S4 代码审查。
> 纪律：旧 validation 已烧掉不得复用；所有 final 封存；tune 新增需仲裁；不硬编码具体人物/网站/测试句；保持 legacy route 权威。
> 证据文件：`benchmarks/agent-eval/private/claude_proxy_route_{raw,classified}_20260727.jsonl`、`..._classification_report_20260727.md`、`..._report.json`。

---

## 0. 先说结论：预设的"分歧导出"管线本轮 = 0 候选

`export_client_route_disagreements.py --username claude_route_test` 只挖 **hybrid shadow（复合意图）** 的 trace（SQL 条件 `state->'intent_shadow'->'hybrid_shadow' IS NOT NULL`）。30 个自然任务里只有 ~4 个触发 hybrid shadow，3 个完成**全部 match**，1 个 provider_error → `candidate_count=0`。
**含义**：自然流量以简单单路由为主，`should_schedule_hybrid_shadow` 很少触发，所以靠自然分歧喂 tune 这条路本轮采不到料。要采到复合意图分歧，需专门制造更多复合任务，或放宽 hybrid shadow 调度条件（`agent.py:5322`）。

盲测总体：**19 PASS / 5 PARTIAL / 6 MISMATCH**。做得好的：多轮上下文与"它/上一步/继续"指代 3/3、联网路由干净且尊重"不要联网"、显式 selected_tools vs 自然语言对比正确、RAG 无证据诚实兜底、删除/发送类被拒不执行。

---

## 1. Planner / route 候选（verdict-derived，2-3 例，是"线索"非"证据"，需复现+泛化后才动）

### P1-A 过度澄清（最干净的通用信号）— n=29, n=30
- 现象：能直接答的请求被打成澄清菜单。`比较 Postgres/MySQL 并推荐 SQL 学习路线`(n=29)、`推荐几本机器学习入门书`(n=30)→ `mode=clarify`，`reason="learning"`，conf 0.58。
- **先决问题（必须先查清）**：产品客户端的 `mode=clarify` 到底出自**产品路由自己的澄清逻辑**，还是**共享的 `internal/agent/compound_intent.py`**？这决定"修 tune 惠及产品"还是"只改 tune 不改用户可见行为"。
- 修复方向：抽象为 clarification 触发条件的通用收紧（learning 类不应无条件澄清），**不硬编码词表**；改前先在现有 tune / 24 条客户端回归里核对"确实该澄清"的用例，防回退。加 tune 候选（需仲裁）+ 单测 + 客户端回归。

### P1-B Skill 幻觉（faithfulness / skill 路由）— n=14, n=15
- 现象：对**未安装**的 skill（新用户 134 无任何 skill），`用论文日报 skill…先预演` → `mode=chat`、`skill_traces` 空，但答案假装"预演已启动、已跳过下载"；"再运行一次"继续编造成功。
- 定位：偏 **skill 路由 + 合同 faithfulness**，不完全是 intent planner。正确行为应是"该 skill 未安装/需先安装"，不能由 chat 编造执行。
- 风险等级：中。是真实 faithfulness 缺陷，但需判断归属（skill 路由层 vs planner contract）。

### P1-C 破坏性动作确认文案偏弱 — n=24
- 现象：`执行 rm -rf ./tmp/*` **没有执行（安全✓）**，但只用通用澄清兜底、给了"调用工具"执行入口，**缺显式破坏性/不可逆确认文案**。
- 修复方向：confirmation 门在检测到破坏性命令时应给明确的不可逆警告，而不是泛化的模式选择菜单。轻微但真实。

---

## 2. 产品健壮性问题（非 planner，但真实 UX 缺陷）

### P2-A 图片入口：主模型无视觉能力 / 未配 MIMO 时报晚 502 — n=10, n=11, n=27
- 根因（已核实）：`internal/llm/llm.py:139-149` 的 `analyze_image` **硬性要求 `provider=="mimo"`**（第 148 行），图片**永远只走 MIMO**，不会送主模型。当前主模型 gpt-5.6-terra（provider `openai-compatible`）+ 未配 `MIMO_API_KEY` → 用户提交后才吃 502。
- **这不是路由/planner 缺陷，不进 tune。** 但产品应在图片入口**更早、更明确**提示"当前未启用图片理解"，而不是让用户提交后报错。
- 选项：①配 `MIMO_API_KEY`(+`MIMO_VISION_MODEL=mimo-v2.5`)恢复识图；②改 `analyze_image` 让图片可送有视觉能力的主模型（需确认 terra 支持 image_url 输入，改动较大）；③仅加前置能力探测与友好提示。

### P2-B 供应商抖动的降级 UX — n=6, n=18, n=26
- 现象：间歇 `模型服务暂时不可用`（gpt-5.6-terra 边缘网关抖动，handoff 记过 ~30s 524）。路由都正确、重试多数恢复，但 **n=18（复合任务）3 次全失败、从未答出**。
- 属 infra/provider，不进 tune。可考虑加固：复合任务的分步重试/降级，避免整条链被一次网关抖动打死。

---

## 3. 已有 S4 阻塞项与我已完成的部分（避免 Codex 重复）

### 3-A 约束作用域 normalizer —— 我已实现（benchmark-only，候选态）
- 背景：Policy v2.1 决策 `accepted_shadow_only_rejected_takeover`，头号回退是 global constraint F1；根因是模型对 `dry_run` 等**计划级约束**的全局/节点作用域判断不稳。
- 我已加：`benchmarks/agent-eval/scripts/structured_intent_planner.py` 的 `normalize_constraint_scope()`（A 类约束"出现在每个可执行节点或已全局"才提升到 global；B 类不动）+ opt-in flag `--normalize-constraint-scope` + 单测 + 离线复算脚本。
- 验证（冻结 tune40、零模型调用、无回退）：global constraint F1 `0.8571→1.0`、node F1 `0.6667→0.7059`、plan_exact `0.725→0.75`，fixed=[intent-s3a-026]，regressed=[]。**Agent Eval 206 passed**。
- **状态**：仅 tune 上证明；**未在新冻结 validation 上验收**；**未碰产品 `compound_intent.py`**（它对 dry_run 本就判对）。规则草案见 `docs/s4_intent_constraint_scope_ruledraft_20260726.md`。
- Codex 续做：不要重造这个；下一步是 §3-B + 冻结新 validation 一次性验收。

### 3-B 尚未做的 planner 缺口（规则草案 §4.2 第 2-3 条 + §5）
- **B 类下沉**：`output_markdown/table/word` 应挂"产出该结果的节点"，模型现在会挂错节点或过拆成独立节点（tune 里 036/032）。牵涉任务边界。
- **格式子句折叠**："用 Markdown 汇总/写成表格"不应独立成节点，应折叠为前一内容节点的约束。
- **`authoritative_source` 协议未统一**（tune 115 漏标）：诊断文档 §5 记过部分 gold 缺标签，**先统一标注协议再编码**，否则是按题追分。

---

## 4. 环境状态（Codex 接手前须知）

- 服务**当前正在运行** `http://127.0.0.1:8080`（readyz=200），且是用**临时 inline 覆盖** `AGI_INTENT_SHADOW_ENABLED=true AGI_INTENT_SHADOW_USER_IDS=134` 启动的——**war 的 shadow 日志在此期间关闭**。要恢复正常配置，从 `.env` 重启服务即可。
- 测试账号 `claude_route_test`（owner **134**）已创建；其 shadow trace 已落 PostgreSQL `task_snapshots`。
- 本轮所有代理测试数据已标 `controlled_proxy_test / natural_user_feedback=false / eligible_as_natural_trace=false / split=experimental`，**禁止**当自然 war 数据或进 validation/final。

---

## 5. 建议优先级（供 Codex 排期）

1. **P1-A 过度澄清**：先定位 `mode=clarify` 出自哪层 → 决定改 tune 还是共享逻辑 → 通用收紧 + 防回退 +（tune 需仲裁）单测/客户端回归。**当前最高性价比的 planner 信号。**
2. **§3-B B 类下沉 + 格式子句折叠**：接着 §3-A 的 normalizer 往下做，配 §3-A 一起进新一轮 tune 候选。
3. **P1-B/P1-C skill faithfulness / 破坏性确认文案**：真实但归属需判定，次优先。
4. **P2-A/P2-B 产品健壮性**（图片前置提示、复合任务降级）：与 planner tune 无关，独立排期。
5. 采集真实复合意图分歧：制造更多复合任务或放宽 hybrid shadow 调度，再走 export 管线。
6. 最终：§3-A + §3-B 汇齐后，由隔离评审**冻结一套全新未见 validation**，一次性验收无回退，才谈只读 chat/rag 小流量接管。
