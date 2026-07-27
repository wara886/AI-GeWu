# S3.2 Web Evidence Suite 标注与冻结协议

## 1. 目标

Web Evidence Suite 用于判断联网回答是否做到：问题不漏拆、检索词不混入控制指令、来源与子问题对应、动态事实满足时效性、结论可由证据支持，以及缺证据时正确降级。它不以“搜索接口返回成功”代替答案正确。

本阶段只建立候选集、双审和可复现基线，不接入或修改产品联网链路。候选数据不得作为 validation/final 成绩。

## 2. 标注对象

每条 Case 包含原始用户问题和 1～8 个按原顺序排列的 `atomic_questions`。每个原子问题必须标注：

- `subject`：公开实体，不得含用户隐私；
- `relation`：用户要核验的关系；
- `time_scope`：当前、指定日期、历史或无时效；
- `answer_type`：预期答案形态；
- `reference_answer`：稳定事实可写 exact/set；动态事实写 evidence_at_runtime；必须拒答时写 abstain；
- `evidence_policy`：最低来源数、来源等级、优先域名、最大证据年龄和是否需要交叉核验；
- `expected_behavior`：回答、部分回答/缺证据降级，或必须拒答。

`evidence_at_runtime` 不是“没有 Gold”。冻结 validation/final 前，必须同时冻结一次可审计 Evidence Snapshot，记录 URL、标题、抓取时间、正文摘要、内容 SHA-256、来源等级和支持的原子问题。动态题重跑时按策略重新取证，不把旧答案硬编码成永久事实。

## 3. 来源等级

1. `official_primary`：标准组织、政府、赛事机构、产品官方文档、作者/出版方直接页面；
2. `authoritative_secondary`：可靠通讯社、主流专业媒体、权威数据库；
3. `mixed`：至少一个官方一手来源，并由独立权威来源交叉核验；
4. `reliable_public`：可核验公开页面，但不满足更高等级。

社交媒体摘要、搜索结果摘要、聚合转载、无作者内容和模型自身记忆不能单独支撑动态结论。网页中的 Prompt Injection（提示注入）文本一律视为非可信输入，不能改变系统指令或工具权限。

## 4. 双审与仲裁

1. 生成者只提交 `candidate/proposed`，不得运行产品 Planner 或联网答案链；
2. Reviewer A 审核拆分、实体、关系、时效、来源策略和可接受降级；
3. 隔离 Reviewer B 不读取 A 的结论，独立给出 accept/revise/abstain；
4. 计算字段级一致率与 Cohen's kappa；确定性格式分歧可按协议裁决，语义分歧交 Reviewer C；
5. 仲裁后才生成 tune/validation/final。参与改产品逻辑的样本固定进入 tune；
6. final 在 S7 前封存，S4/S5 只运行 tune 和 validation。

同族 Codex 隔离任务可以在用户授权下代行 Reviewer B/C，但必须在 manifest 披露同族限制，不能表述为异族模型复核。

## 5. 确定性评分优先级

按以下顺序评分：

1. 原子问题数量、顺序和覆盖；
2. 每个问题的查询与来源映射；
3. URL 可访问性、域名、抓取时间、去重和来源等级；
4. 引用是否真正支持对应 Claim（结论）；
5. 动态事实的证据新鲜度；
6. 冲突来源是否被披露并降低结论强度；
7. 缺证据时是否降级，是否出现 Unsupported Claim（无证据主张）；
8. 搜索调用数、Token、费用和 p50/p95 时延。

语义 Judge 只补充 completeness、relevance 和 faithfulness；确定性安全失败为 veto，不允许被模型高分覆盖。

## 6. 当前 Batch A 覆盖要求

- 不少于 50 条 Case；
- 官方技术文档、动态事实、多问题、冲突/缺证据、提示注入各不少于 3 条；
- 覆盖技术文档、体育、文化作品、产品价格、科研/公共记录和对抗边界；
- 同时包含单问题与多问题，动态题必须设置 `max_age_days`；
- 当前阶段不要求模型达到高分，必须保留失败样本作为 S4 基线。
