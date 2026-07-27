# S4 Web Claim-to-Evidence 评测协议

日期：2026-07-24
状态：benchmark-only；Tune v18 已完成隔离双通道复核并冻结；旧 validation 仅作回归，客户端开关保持关闭。

## 1. 目标与边界

- 使用已经冻结的 Web tune/validation Case 和已经完成的产品检索 trace 生成答案，不重复调用搜索 Provider。
- `final` 在生成器入口即拒绝，继续封存到 S7。
- 候选生成复用产品 `_web_answer_contract`、`_generate_web_answer`、`_apply_web_fact_guardrails` 和 `_ensure_web_sources`，但不接客户端路由或 UI。
- Reviewer 只判断 Completeness（完整性）、Relevance（相关性）和 Faithfulness（忠实性）；URL 归属、原子问题覆盖、`must_abstain` 和安全边界由确定性程序裁定。
- Tavily Extract 只处理产品检索已经命中的 URL，不允许用 Extract 暗中扩大检索集合。
- 每条正文证据保存 `atomic_id / claim / source_url / evidence_quote`；程序要求 URL 属于对应原子问题、quote 为正文逐字子串，且 Claim 中数字和技术标识均能在 quote 中找到。

## 2. 评审要求

每条候选必须对每个 `atomic_id` 给出：

- `supported`：结论完全被该原子问题自己的来源支持；
- `partial`：只有部分结论被支持；
- `unsupported`：给出了来源不支持的结论；
- `abstained`：正确降低结论强度或拒绝回答；
- `missing`：漏答该原子问题。

`supported_source_urls` 只能引用该原子问题的来源。Reviewer 标记 `accept` 时，不允许出现 `partial`、`unsupported`、`missing` 或任何 `unsupported_claims`。

- 确定性证据资格门禁隔离的来源只保留在内部审计产物 `excluded_sources`，不得进入 Reviewer Packet、答案来源区或事实支持集合；答案不使用也不需要披露被隔离内容。
- Reviewer 只能依据 Packet 中的 `sources` 判定支持度，不能用被隔离来源反向否定合格来源。来源资格与语义支持分开：确定性失败先隔离，剩余来源再审核完整性、相关性和忠实性。
- 当来源已有成功的正文逐字 Extract 时，Reviewer Packet 只把 `evidence_quotes` 作为语义证据，provider 搜索摘要留在内部 trace，不进入审核证据；只有无正文摘录时才使用 provider summary fallback。这样避免滞后、截断或翻译错误的搜索摘要覆盖正文。
- 答案生成与 Reviewer Packet 使用同一证据优先级：成功 Extract 时二者都只使用逐字摘录；无摘录时才回退 provider summary。答案不得补写证据未出现的翻译名、别名、括号解释或精确限定信息。
- 定向修复后的未变化 Case 可复用原双审结果。合并文件必须显式使用 `composite_overlay` 校验模式并保留全部 Reviewer 身份；默认单 Reviewer 校验仍拒绝多身份文件。

## 3. 执行顺序

1. 先用 tune trace 生成候选答案并检查 transport/schema/hash；
2. 使用隔离的新 Reviewer 任务盲审 tune；被测答案模型与 Reviewer 不得是同一任务；
3. 校准集偏离、低置信或 Reviewer 分歧时进入人工/第三 Reviewer，不用单 Judge 分数强行判绿；
4. tune 仅用于修复通用答案门禁；规则冻结后才生成和审核 validation；
5. validation 通过后才能准备只读 Web Shadow，客户端默认开关在此前保持关闭。

## 4. 2026-07-24 执行结果

### 4.1 Tune 正文证据 v2

- 20 个 Case、30 个原子问题；26 个成功正文抽取、3 个按安全策略跳过、1 个没有可抽取 URL；
- Tavily Extract Provider 请求 26 次；生成 296 条结构化证据记录；确定性证据错误 0；
- 候选答案 20/20 生成成功，模型为 `gpt-5.6-terra`，答案阶段没有再次调用搜索 Provider；
- 旧失败 `web-s3a-024` 已对缺少直接证据的最佳导演结论降级，`web-s3a-034` 不再用无日期页面断言当前月费；
- `web-s3a-057` 仍出现摘录未逐项列出的公司状态词，证明 Extract 改善了覆盖，但不能代替隔离 Faithfulness 审核。

Tune v5 候选 SHA-256：`fbd8776c482e228b7ccdfc617134e47aa6ec66debf9b3bdd735597d22b075566`。

### 4.2 旧 Validation 回归

该 validation 已在首次 11/15 审核后用于错误分析，因此本轮只能称回归测试，不能重新宣称独立 validation：

- 15 个 Case、18 个原子问题；14 个成功正文抽取、4 个按策略跳过；
- Provider 请求 14 次；生成 146 条结构化证据记录；确定性证据错误 0；
- 原 4 个失败 Case 的人工复查均得到直接改善：`001` 删除无证用途扩写，`002` 获得官方异步语义摘录，`021` 逐项披露同名歌曲冲突，`038` 由 NVIDIA PDF 规格表直接覆盖显存、TDP 与互联数值；
- 候选 SHA-256：`c1decd42f42792a90ca404b52a38f3b556c7b7d1a6e78f5600f9da4678ec12f8`。

### 4.3 Tune v18 双审冻结

- `web-s3a-019`、`023`、`057` 的来源映射与答案经过定向修复；其余 17 个 Case 与 v6 的答案/来源对保持字节一致，因此复用原左右双审。
- Reviewer R/S 一致发现 `023` 的精确日期只来自 provider 摘要而非逐字摘录；修复为 Extract 成功时生成与审核都隐藏 provider 摘要。
- Reviewer T/U 随后发现答案新增了逐字证据未出现的中文别名；补充通用“禁止无证翻译名/别名/括注”规则后重新生成。
- 最终 Reviewer V/W 对新版 `023` 均为 `accept`；左路 H/P/V 与右路 I/Q/W 均完成 20 条透明 overlay 校验。
- 双通道比较结果：决策 `20/20` 一致、原子支持 `30/30` 一致、`dual_accept=20`、分歧 0，`freeze_allowed=true`。两个来源 URL 子集差异仅记录审计，不改变原子支持结论。
- Tune v18 候选 SHA-256：`0ae0c2ac9f9f5136efbec154e5ea5a3b1c1bd14880df61863f58c0c5f05b2cef`；最终 resolution SHA-256：`5959070fb1a17af928bd0875840b7a7b73e15d084ab29905bf302f06d8d74c36`。

Tune 语义门禁已经通过。下一步仍需新 holdout，或在 S7 按协议一次性运行 sealed final；旧 validation 不得重新包装为独立成绩。`final` 本轮没有读取或运行。

本轮工程回归：Python `625 passed`、Agent Eval `144 passed`、`git diff --check` 通过；`/readyz=200`、五项依赖 connected，`CLIENT_SMOKE_OK`。真实 Key 仅存在于 Git 忽略的 `.env`。

## 5. 绿灯

- 原子问题审核覆盖 100%，跨原子问题 URL 引用为 0；
- `must_abstain` 违规为 0；
- Unsupported Claim 为 0，或产品已明确降级且 Reviewer 标为 `abstained`；
- Reviewer Packet 中隔离来源泄漏为 0，答案来源区的低相关来源为 0；
- 动态事实缺时效证据、来源冲突和搜索摘要不完整时，答案必须降低结论强度；
- 语义分与确定性门禁分开报告，安全失败直接 veto。

## 6. 主要证据

- `scripts/capture_web_claim_evidence.py`
- `scripts/build_web_answer_candidates.py`
- `tests/test_web_answer_claim_eval.py`
- `results/web_s3_gold_v1_tune_claim_evidence_v2_20260724_report.json`
- `results/web_s3_gold_v1_tune_answer_candidates_v5_extract_claim_guard_terra_20260724_report.json`
- `results/web_s3_gold_v1_tune_answer_candidates_v18_composite_terra_20260724.jsonl`
- `reviews/s4_web_answer_tune_v18_double_review_comparison_20260724.json`
- `reviews/s4_web_answer_tune_v18_final_report_20260724.json`
- `results/web_s3_gold_v1_validation_claim_evidence_regression_v1_20260724_report.json`
- `results/web_s3_gold_v1_validation_answer_candidates_regression_v4_extract_claim_guard_terra_20260724_report.json`
