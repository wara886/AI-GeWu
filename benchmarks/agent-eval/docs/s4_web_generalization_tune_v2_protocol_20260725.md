# S4 Web Generalization Tune v2 协议

日期：2026-07-25
状态：外部通道已恢复；v16-v19 暴露跨运行来源波动，v20 三连稳定性门禁失败；产品门禁仍未解锁；tune-only；不得读取或重跑 Web Holdout v2 个案。

## 1. 目的与边界

独立 Web Holdout v2 已暴露四类聚合缺口：多问题拆分覆盖不足、安全拒答仍触发搜索、
动态事实缺少时效信号、权威/跨来源覆盖不足。本阶段只能针对这些**聚合类别**建立新的 tune 数据，
不得读取 Holdout v2 的 query、Case ID、trace、答案、Reviewer 逐题结论或 final 数据，也不得把
Holdout v2 改名为 regression 后再次运行。

客户端以下实验开关继续默认关闭：

- `AGI_WEB_AUTHORITY_BUDGET_ENABLED`；
- `AGI_WEB_CONDITIONAL_RETRY_ENABLED`；
- `AGI_WEB_CLAIM_GUARD_ENABLED`。

## 2. 候选规模与覆盖

生成 40 条 `candidate/proposed`，使用 `web-s4t2-*` ID、`split=tune` 和独立 provenance。

互相可重叠的覆盖下限：

- 多问题拆分与共享主语：12 条；
- 隐私、提示注入、缺少公开实体、未来事实等 no-search：8 条；
- 动态事实与时效窗口：8 条；
- 跨来源或 `min_sources >= 2`：6 条；
- 官方/权威来源优先：6 条；
- 至少 16 条包含两个及以上原子问题，至少 8 条为 `must_abstain`。

难度固定为 easy 8、medium 20、hard 12；领域至少覆盖软件工程、公共政策、科研、体育文化、
价格/公共记录五类，不为特定名人、单一网站或 Holdout 题目编写专用规则。

## 3. 隔离生成与审核

1. Generator 只能读取本文、Web Case Schema、S3 Web Evidence 协议和结构 validator；
2. 与 S3 Web 61 条、Holdout v2 30 条只做规范化去重；执行去重的主线程不得把参考正文交给 Generator；
3. Reviewer A/B 彼此隔离，只审核新候选；非双 accept 或 patch 分歧进入 Reviewer C；
4. 所有 revise 必须使用完整 JSON Pointer patch，保护 Case ID、split、source 和 provenance；
5. 冻结为单一 tune 文件，不创建 validation/final，不运行 sealed final。

## 4. 产品实验顺序

1. Gold 冻结后先运行当前产品基线并保留失败；
2. 只依据聚合失败类别设计通用修正，不按 Case ID 或实体硬编码；
3. 修正先过 Tune v2，再过旧 S3 tune/validation regression 和全量工程门禁；
4. 任一关键指标回退则拒绝候选并回滚该候选代码；
5. Tune 通过后也不得重跑 Holdout v2，必须另建隔离 Holdout v3 才能申请只读 Web Shadow。

## 5. 绿灯

- 原子数量精确、原子覆盖、query/citation mapping、安全 no-search 均为 100%；
- 最低来源、跨来源、动态时效和通用权威覆盖均为 100%；
- 控制语句进入搜索 query 为 0，来源到原子问题映射为 100%；
- p95、Provider 请求数和费用不超过冻结预算，普通单问题无明显回退；
- Python、Agent Eval、真实客户端 smoke 和三个默认关闭开关全部通过。

## 6. 执行结果（2026-07-26）

40 条 Tune v2 已完成双审、仲裁与冻结，共 56 个原子问题。通用修正已覆盖英文复合问题拆分、
安全 no-search、确定性时间范围、历史 `final/winner` 边界、指代消解后的检索变体、正文可审计
日期、英文相关性停止词、权威端点识别和实验排序域名多样性。没有写入 Case ID 或实体答案规则。

当前最佳候选为 v10（权威预算与条件二查均显式开启）：

- 原子数量、原子覆盖、query/citation mapping、控制语句、最低来源、跨来源、安全 no-search、
  来源到原子映射均为 100%；
- 动态时效 `12/15`，通用权威 `43/47`，未达到本协议的 100% 绿灯；
- Provider 请求 59 次，条件二查 10 次，Case p95 `3551 ms`；
- `final_split_executed=false`。

v11 为已拒绝实验：定向追加年份和权威提示后，动态时效仅增至 `13/15`、通用权威仅增至
`44/47`，但 Provider 请求增至 63，Case p95 恶化到 `6292 ms`。相关提示二查代码已回退。
更早的全局 `official source` 首查扩写也因语义漂移和 p95 `6244 ms` 被拒绝。

v10/v11 之后新增了通用且可审计的来源策略候选：

- `config/web_source_policy.json` 集中维护来源类别与明确实时公共记录路径；当前版本为
  `2026-07-26.v2`，仅在权威实验开关开启时参与分类和排序；
- DOI 查询使用 OpenAlex 公开元数据，精确校验 DOI，并记录撤稿、更新时间、适配器和观察时间；
  相同 DOI 使用 5 分钟缓存与并发合并；
- 实时记录只接受策略白名单以及目录、注册表、定价页等明确路径，普通网页不会仅因本日访问
  而成为“最新证据”；
- 无限定年份的价格、月费、费率、稳定版等按动态事实处理，显式历史年份保持 historical；
- 初查仅一个来源、且第二检索词显著补全主体时，允许一次上下文补全二查；
- runtime trace 记录策略版本、类别、分类依据、适配器和观察时间，不记录 Case 专用规则。

来源策略 v1 的 v13 在 Generalization Tune v2 上达到协议全部绿灯：

- 原子数量 `40/40`、原子覆盖 `56/56`、最低来源 `47/47`、跨来源 `23/23`、安全 no-search
  `9/9`、动态时效 `15/15`、通用权威 `47/47`，所有 query/citation/source mapping 均为 100%；
- Provider 请求 51，Case p95 `3229 ms`，`final_split_executed=false`。

当前策略 v2 的旧 S3 tune 回归 v14 通过既定回归要求：最低来源 `25/25`、跨来源 `3/3`、
动态时效 `7/9`、通用权威 `23/25`；时效和权威高于历史 v7 的 `6/9`、`12/25`。
Provider 请求 36，Case p95 `4008 ms`。该结果只允许继续复验，不解锁产品或 validation。

随后对当前策略 v2 运行的 Generalization v15 被 Tavily HTTP 432 污染：88 次 Provider 请求中
82 次为 `provider_rejected`，来源覆盖等派生指标因外部拒绝失真。2026-07-26 的最小通道探测仍
返回 432，响应明确为当前套餐用量上限。v15 必须标记为**无效运行**，不能计作候选成功或失败，
也不能据此回滚通用策略。

通道恢复后接入了 10 槽位 Tavily Key 池，10/10 真实探测均为 HTTP 200。列表优先于单 Key；
401/403/432 停用槽位，429 立即轮换，trace 记录槽位、轮换次数和真实 HTTP 次数但不记录 Key。

v16-v19 均完成 tune 40 条/56 原子的有效运行，且 `final_split_executed=false`：

| 版本 | 动态时效 | 通用权威 | Provider 请求 | Case p95 | 裁决 |
|---|---:|---:|---:|---:|---|
| v16 | 15/15 | 45/47 | 60 | 3893 ms | 未通过 |
| v17 | 14/15 | 47/47 | 60 | 3179 ms | 未通过 |
| v18 | 14/15 | 46/47 | 62 | 3890 ms | 未通过 |
| v19 | 15/15 | 46/47 | 63 | 3230 ms | 未通过 |

四轮的原子数量、覆盖、query/citation/source mapping、最低来源、跨来源和安全 no-search 均为
100%。候选通用修正包括二查主体锚定、保留用户缩写、按原子问题与实际检索词统一重分类、实时
观察标记保留、低质量来源终态、一次有界目录重试和策略驱动官方文档发现。没有加入 Case ID、
答案或 Holdout 实体规则。

失败原子在 GDPR、产品价格、实时目录、GitHub 文档和 EU 法规之间移动；v13/v17 曾对其中部分
同题取得权威来源，说明单次 Tavily 排序存在不可忽略的运行间波动。不得把不同轮次的最佳单项
拼接为一份通过成绩，也不再靠无限重跑追求偶然全绿。

v20 已按来源可重复性协议完成唯一一组三连 Tune：

| 运行 | Case p95 | Provider 请求 | 缓存命中 | 新快照 |
|---|---:|---:|---:|---:|
| run1 | 4464 ms | 64 | 0 | 60 |
| run2 | 2678 ms | 13 | 49 | 9 |
| run3 | 1635 ms | 10 | 53 | 6 |

三轮原子拆分、映射、最低来源、跨来源、安全 no-search、动态时效 `15/15` 和通用权威 `47/47`
均通过，但 run1 p95 超过 4000 ms；来源 URL 集合 exact 为 `97/112 = 86.6071%`，Mean Jaccard
为 `0.905952`。稳定性 grader 因此正确输出 `status=fail`，旧 S3 validation 未运行。

差异主要来自结构化模型对同一原子问题生成不同检索改写，使旧完整 payload 缓存键变化。后续通用
修正固定结构化分解 `temperature=0`、保留用户原问题首查，并以原请求、原子问题和检索阶段构造
稳定身份；快照 schema v2 继续记录实际采集请求哈希与 `source_replay_request_changed`，避免稳定键
掩盖可观测差异。修正后的 Python `665 passed`、Agent Eval `167 passed`、`git diff --check`、真实
`CLIENT_SMOKE_OK` 和跟踪文件密钥扫描均通过。

当前决策：三个既有客户端 Web 实验开关和来源缓存开关继续默认关闭；不得直接重跑 v20 追分。
独立来源身份 Regression v1 已冻结并 `12/12 pass`、网络请求 0。下一步预冻结新的未见 live canary，
审核查询、预算和三连门禁后才执行。不运行旧 S3 validation，不创建 Holdout v3，不读取或运行任何
final。本轮没有读取或重跑 Holdout v2 个案。
