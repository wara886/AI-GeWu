# S3.3 Paper Selection Suite 标注与冻结协议

## 1. 目标与边界

本 Suite 只评估论文发现和入选判断，不评估 PDF 全文分析、摘要生成、图片提取或 Word 排版。目标是回答：候选是否属于目标领域，能否作为“近期前沿”或“正式高质量论文”，是否已撤稿，是否存在合法开放全文，以及证据不足时是否降级。

候选抓取器与产品 `paper-daily-digest` 排序器隔离。建立 Gold 前不得修改产品查询词、排名权重或白名单，也不得把候选标题、DOI、venue 写入产品规则。

## 2. 数据规模与候选来源

- 非成像光学 100 篇，Agent 100 篇；
- 候选必须来自可审计的 arXiv、Crossref、OpenAlex 或 Semantic Scholar 元数据；
- 每条保存检索 query、provider ID、落地页、抓取时间和元数据证据 URL；
- 候选允许包含负样本：偶然关键词命中、医学成像、普通工作流冒充 Agent、无合法 PDF、撤稿或元数据不足；
- DOI、去版本 arXiv ID、规范化标题三层去重，发现重复时保留证据更完整的一条。

候选集不是成绩。`is_open_access=unknown`、`retraction_checked=false` 或 `peer_review_checked=false` 必须保持未知，不能按否定事实处理。

## 3. 领域与入选标签

### 非成像光学

高相关对象包括 CPC、étendue、光学聚光器、照明自由曲面、太阳能聚光、光线追迹和辐亮度守恒。仅把 luminescent solar concentrator 当应用背景、仅讨论医学/显微成像、仅出现 optics 但不解决非成像设计问题的论文不算高相关。

### Agent

高相关对象包括 planning、tool use、memory、multi-agent coordination、Agent evaluation/reliability/safety、web/embodied agents。仅使用 LLM 完成单轮分类、摘要或普通 RAG，而没有自主决策、环境交互或工具闭环的论文不能仅因标题出现 agent 而入选。

### Selection Role

- `frontier`：相对当前评测日期足够新，且方法或评测有明确增量；预印本允许入选，但必须明确其非同行评审状态；
- `formal`：同行评审状态与正式 venue 可核验，方法和实验信息足以支撑质量判断；
- `both`：同时满足两类；
- `neither`：领域相关但不适合日报两个槽位；
- `insufficient_evidence`：无法从冻结证据作出判断。

venue 名称不是质量结论。不得仅通过字符串包含 Nature、Science、ACL 等把论文标为高质量；撤稿状态、文章类型和具体 venue 必须单独核验。

## 4. 双审与仲裁

1. 生成者提交 200 条 `candidate/proposed`，Gold 全部为 `pending`；
2. Reviewer A 逐篇独立审核 topic relevance、selection role、同行评审、撤稿与 OA 证据；
3. 隔离 Reviewer B 不读取 A 的文件，按同一 Schema 审核；
4. 比较 decision、topic relevance、selection role 和 exclusion reasons，计算一致率与 Cohen's kappa；
5. 元数据冲突先回到 DOI/出版方/Retraction Watch/Crossref/OpenAlex 等来源补证，不能用多数投票替代事实核验；
6. 仲裁后分层冻结 tune/validation/final。参与修改产品选择逻辑的 Case 只能进入 tune；
7. S5 前只运行 tune/validation，final 持续封存。

若 A/B 的 `topic_relevance` 与 `selection_role` 完全一致，仅 `decision` 或
`exclusion_reasons` 不同，可由确定性规则收口：双方均无 `proposed_patch` 时忽略
decision 风格差异；排除理由按最终核心标签和冻结证据重新生成，不做可能引入错误
事实的简单并集。任一核心标签不同则必须进入 Reviewer C。

同族 Codex Reviewer 只能在用户授权下代行隔离评审，manifest 必须披露限制。

## 5. 冻结与评分门禁

冻结集至少同时覆盖：

- 两个 track；
- frontier、formal、both、neither 与 ineligible；
- 预印本、期刊/会议、OA 已确认与 OA 未知；
- 领域误入、偶然关键词、无 PDF、同行评审不明与元数据不足；
- 同 DOI/arXiv/标题重复的去重边界。

核心指标为 Precision@2、领域误入率、正式同行评审比例、合法 PDF 可得率、重复率和降级正确率。下载成功率、全文解析、图片覆盖、Word 可读率属于 S5 执行链指标，不得混入本 Suite 的选择分数。
