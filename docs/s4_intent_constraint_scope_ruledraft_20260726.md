# S4 Intent 约束作用域失败清单与规则草案（tune-only）

日期：2026-07-26
数据边界：仅读取冻结 tune40（`intent_s4_policy_v2_1_tune_40`，SHA `c39d8d53…`）及其已跑结果；validation30 仅作**只读机制确认**，不针对单题加规则、不重跑；final 未读取、未运行。
结论：**阻塞接管的"global constraint F1 → 0"是单题+小分母放大，真正根因是缺一套"约束作用域分类"，两个 planner 各犯一半。修复应落在一个可共享的确定性归一层，而不是继续调 prompt。**

## 1. 先纠正一个认知：global F1 归零不是大面积崩盘

validation30 里**期望全局约束的题只有 1 条**：`intent-s3a-030`「把服务器清理命令列出来并预演影响，先别执行」的 `dry_run`。

- Policy v2.1 在该题把 `dry_run` 挂到了节点 i1，全局输出为空。
- 全局约束 precision=1.0 / recall=0.0（分母=1）→ F1 从 0.6667 直接归零。

也就是说 `global constraint F1: 0.6667 -> 0` 由**一道题**决定，不是能力全面回退。这不改变"要修"的结论，但把严重度和修复面都缩小到一个点。

## 2. 失败清单（tune40，唯一合规来源）

约束相关只有 5 题失败（tune 其余 35 题约束判定正确，这也是 tune 约束 F1 偏高的原因）。

| case | query 摘要 | 期望 | planner 实得 | 失败类型 |
|---|---|---|---|---|
| `intent-s3a-026` | 模拟批量重命名，先别实际改名 | global=`dry_run` | global=[]，i1 节点=`dry_run` | **dry_run 该全局→挂了节点** |
| `intent-s3a-036` | …整个过程只预演…最后用 Markdown 汇总 | i2=`output_markdown` | i3=`output_markdown` | 格式约束挂错节点（拆出多余 i3） |
| `intent-s3a-032` | 从知识库找保留期，再写成表格；全程不要外网 | i1=`output_table` | i2=`output_table` | 格式约束挂错节点（拆出多余 i2） |
| `intent-s3a-115` | 论文日报→核对数据集主页→写可信度点评 | i3=`authoritative_source` | 全部节点为空 | authoritative_source 整体漏标 |

validation 只读确认：`intent-s3a-030` 与 026 是**同一个 dry_run 作用域根因**。修好 026 一类，global 门禁即解锁。

## 3. 根因：两个 planner 是镜像 bug

在 026/030/036/032 上分别跑两个 planner：

| 约束 | 正确作用域 | 确定性 `compound_intent.py` | 模型 `structured_llm_policy_v2_1` |
|---|---|---|---|
| `dry_run`（预演/先别/只模拟） | **全局** | ✓ 全局 | ✗ 单动作时挂节点（026） |
| `no_network` / `knowledge_only` | **全局** | ✓ 全局 | ✓ 全局 |
| `output_markdown` / `output_table` / `output_word` | **节点（产出该结果的节点）** | ✗ 一律塞全局 | ✗ 挂到尾随节点 / 过拆成独立节点 |

- 确定性版把**整句抽到的所有约束都当全局**（`_extract_constraints(original)`，`compound_intent.py:126`），所以 dry_run 恰好对、但 output_* 全错。
- 模型版更细粒度地往节点挂，所以 output_* 有时对、但整段执行修饰符 dry_run 在单动作场景被局部化；同时把"用 Markdown 汇总/写成表格"这种纯格式子句**拆成独立 chat 节点**再把约束挂上去。

两者都缺同一样东西：**一套"哪些约束属于计划、哪些属于单个任务"的固定分类**。

## 4. 规则草案：约束作用域分类 + 共享确定性归一层

### 4.1 分类（scope taxonomy）

**A 类 · 计划级（永远 global，与节点数无关）** —— 描述"整个请求怎么执行/能不能碰什么"的策略：

- `dry_run`（预演、先别实际、先别执行、只模拟、不要真正）
- `no_network`（不要访问外网、离线）
- `knowledge_only`（只用知识库）
- `no_download`（本次不下载）

**B 类 · 任务级（永远挂节点，绑定产出该结果的节点）** —— 描述"某个交付物长什么样/某步怎么做"：

- `output_markdown` / `output_table` / `output_word`（产出格式，挂到生成该产物的节点）
- `authoritative_source`（挂到需要权威核对的那一步；**见 §5，协议未统一前不编码**）
- `cite_sources`

### 4.2 归一规则（两 planner 共用，纯后处理，可离线测试）

对任意 plan 做 `normalize_constraint_scope(plan)`：

1. **A 类上提**：若 A 类约束出现在任何位置（global 或任一节点），一律提升为 `global_constraints` 并从所有节点删除。→ 直接修好 026 / 030。
2. **B 类下沉并对齐**：若 B 类约束出现在 `global_constraints`，删除，改挂到**触发短语所在的节点**（其 `text` 含"写成表格/用 Markdown/输出 Word"等）。→ 修好确定性版 032/036 的错误全局化。
3. **格式子句不独立成节点**：纯格式子句（"最后用 Markdown 汇总""再写成表格"）不应是一个 route=chat 的独立任务，应折叠为**前一个内容节点**的 B 类约束。→ 消除模型版过拆出的 i2/i3。这条与"任务边界/任务数"簇同源，是本草案唯一需要动分段逻辑的地方，其余两条是纯约束重挂。

### 4.3 为什么落在确定性归一层而非 prompt

- 可离线复算、可写单测、不需重跑模型（v2.1 prompt 已说"输出格式是节点约束"，模型仍犯错 → 再加 prompt 收益低且不可验证）。
- 同一层同时套在**产品 Shadow 的 `compound_intent.py`** 和**benchmark 结构化 planner** 上，两个镜像 bug 一次修掉。
- 归一是幂等的集合操作，不改变路由、依赖、安全动作，风险面小。

## 5. 暂不编码（阻塞在协议）

- `authoritative_source`（115 漏标）：诊断文档 §5 已记录部分 tune Gold 缺该标签、协议不一致。**必须先统一"何时该有 authoritative_source"的标注协议**，再决定归一/prompt，否则是按题追分。本草案不含该项代码。
- 附带观察（不属本次范围，避免混淆）：确定性版对 026 的 route 推断为 `chat`，gold 期望 `tool`——这是路由问题不是约束作用域问题，单列。

## 6. 纪律与下一步

1. 以上规则**只从冻结 tune40 归纳**；旧 validation 已烧掉，**不能用它验证这套规则是否涨分**。
2. 规则进入**下一轮 tune-only 候选**（连同任务边界/指代/确认），由隔离评审**新冻结一套未见 validation** 后一次性验收。
3. 验收门禁不变：规划/路由/依赖/约束/安全/fallback/延迟**全部无回退**，且过 24 条客户端路由集、Python/Agent Eval、真实 smoke，才允许只读 chat/rag 接管。
4. 建议实现顺序：先做 §4.2 第 1 条（A 类上提，解锁 global 门禁，改动最小），再做第 2 条（B 类下沉），第 3 条（格式子句折叠）与任务边界一起做。

机器可读的原始逐题证据：`benchmarks/agent-eval/results/intent_s4_policy_v2_1_tune_structured_terra_v1_20260726.json`。
决策记录：`benchmarks/agent-eval/results/intent_s4_policy_v2_1_decision_20260726.json`。
