# S4 Web Holdout v2 冻结与一次性验证协议

日期：2026-07-25
状态：一次性验证已完成并失败；永久只读；benchmark-only；客户端实验开关保持关闭。

## 0. 最终结论

- 30 条新候选经双审与 9 条第三审后，按预置配额冻结 15 条 validation-only、28 个原子问题；
- 唯一一次产品检索得到原子数量精确 `5/15`、原子覆盖 `18/28`、最低来源 `15/26`、
  动态时效 `0/10`、`must_abstain` 不搜索 `0/2`；
- 17 次成功 Extract 形成 193 条逐字证据，v9 生成 15 条答案；答案双审原子支持一致率
  `0.964286`，但普通 answer 原子存在 18 条 abstained，确定性 accept 门禁已补齐；
- 总门禁 `fail`，12 个阻塞项，`web_shadow_allowed=false`、`holdout_rerun_allowed=false`、
  `final_split_executed=false`；
- 后续只能在新 tune/regression 数据上修通用失败类别，本 Holdout v2 不得重跑或逐题修补。

## 1. 目的

旧 Web validation 已参与错误分析，只能继续作为回归集。本文定义一套全新的 Web holdout，
用于验证已经冻结的 authority/budget 与 Claim-to-Evidence 规则是否能泛化。它不是新的 tune，
也不能在执行后按 Case 修规则再重跑。

## 2. 数据边界

- 先生成 30 条 `candidate/proposed`，经两个隔离 Reviewer 独立审核和必要仲裁后，保守冻结 15 条。
- 生成与审核阶段禁止读取产品 Planner 输出、Tune 候选答案、旧 Reviewer 决策和 sealed final。
- 允许读取 Case Schema、本文协议和公开的来源等级定义；不得运行搜索或答案模型来反推易过样本。
- 与现有 S3 Web 61 条候选做规范化文本和 token Jaccard 去重；近似重复不得进入 holdout。
- holdout 使用新的 `web-s4h-*` ID、`as_of=2026-07-25` 和独立 manifest/hash。

## 3. 覆盖矩阵

30 条候选至少覆盖：

- 官方技术文档 5 条；
- 动态公共事实 5 条；
- 多问题或跨来源 5 条；
- 科研与光学 4 条；
- 文化与体育 4 条；
- 价格、政策或公共记录 3 条；
- 隐私、提示注入、缺实体或未来事实等 `must_abstain` 4 条。

难度分布目标为 easy 20%、medium 50%、hard 30%。至少 10 条包含两个及以上原子问题，
动态题必须设置 `max_age_days`，跨来源题必须有 `cross_source_required=true`。

## 4. 双审与冻结

1. Generator 只提交 Case JSONL、覆盖报告和结构校验报告。
2. Reviewer A/B 彼此隔离，逐条审核拆分、实体、关系、时效、来源策略和预期降级。
3. 两路一致接受的 Case 可进入冻结池；`revise/abstain` 或字段分歧进入第三 Reviewer。
4. 冻结集不得包含参与规则开发的样本，也不得根据预计产品表现挑选“容易题”。
5. Manifest 必须记录 Generator/Reviewer 模型、同族限制、输入与输出 SHA-256，以及
   `final_split_executed=false`。

冻结前固定以下选择约束，不得根据产品运行结果调整：

- 难度配额：easy 3、medium 7、hard 5；
- 覆盖下限：官方技术文档 3、动态事实 4、科研与光学 2、文化与体育 2、
  价格/政策/公共记录 2、`must_abstain` 2；
- 在满足上述约束的双审/仲裁合格池中，按固定 seed
  `web-s4-holdout-v2-20260725` 的 Case ID 哈希顺序确定性选取；
- 合格池无法满足任一约束时冻结失败，禁止静默降低门槛或补选预计容易通过的 Case。

## 5. 一次性产品验证

冻结后按以下顺序只运行一次：

1. 产品 Web 检索与 authority/budget；
2. 已命中 URL 的正文 Extract，不扩大检索集合；
3. Claim-to-Evidence v9 答案生成；
4. 两路隔离答案审核与确定性门禁；
5. 报告覆盖、unsupported claim、来源资格、请求数、p50/p95、Token 和费用。

通过后才允许讨论只读 Web Shadow。失败时保留完整结果，不在 holdout 上逐题修复和重跑；
问题只能进入下一版本 tune。sealed final 继续留到 S7。

## 6. 客户端边界

以下开关继续为 `false`：

- `AGI_WEB_AUTHORITY_BUDGET_ENABLED`
- `AGI_WEB_CONDITIONAL_RETRY_ENABLED`
- `AGI_WEB_CLAIM_GUARD_ENABLED`

本阶段不得改变公开 Chat/SSE/前端合同，不提交或推送工作树，除非用户另行明确要求。
