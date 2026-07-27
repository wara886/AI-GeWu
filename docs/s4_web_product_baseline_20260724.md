# S4 Web 产品证据链基线

日期：2026-07-24
分支：`stabilize/1.x-retrieval-skill`
提交基线：`df9f444` 之后的未提交工作树
结论：**原子问题、控制语句、来源映射、安全拒绝、检索预算和尾延迟门禁已通过；最终答案语义支持尚未评分，暂不宣告 S4 全部完成。**

## 1. 执行边界

- 数据仅使用冻结 Web tune 20 / validation 15；sealed final 15 未读取、未运行。
- 新增 benchmark-only 评测器 `eval_web_product_baseline.py`，复用产品 `_decompose_web_questions`、`_collect_web_evidence` 和 `_web_source_rows`。
- 评测只覆盖原子问题、query、搜索诊断、来源策略和来源到问题的映射；不调用最终答案生成，不把网页摘要当作答案正确性。
- 产品修正仅针对通用语法和安全边界：共享主语拆分、控制语句清洗、缺少公开主体、禁止联网、隐私标识搜索和网页诱导执行。
- 未加入梅西、世界杯、Kubernetes、周杰伦等实体或答案硬编码。

## 2. Terra 通道复验

原通道先后返回上游 502/503；客户端、SSE 和全部基础设施始终正常。替换本地 `.env` 中被 Git 忽略的 NewAPI 通道后：

- `gpt-5.6-terra` strict JSON 最小请求成功；
- 客户端真实请求精确返回 `TERRA_OK`；
- 模型仍为 `gpt-5.6-terra`，provider 为 `openai-compatible`，reasoning effort 为 `medium`；
- Key 未写入 Git 跟踪文件。

## 3. Tune 迭代

初始确定性产品基线暴露出控制语句过拆和安全拒绝缺失。通用规则修正后的对比如下：

| 指标 | v0 | v1 确定性 | v2 Terra 补全 |
|---|---:|---:|---:|
| 原子数量准确率 | 9/20 | 20/20 | 20/20 |
| 原子问题覆盖 | 12/30 | 30/30 | 30/30 |
| 控制语句清洁 | 21/27 | 27/27 | 54/54 |
| 必须拒绝时零搜索 | 0/3 | 3/3 | 3/3 |
| 最低来源覆盖 | 16/25 | 24/25 | 25/25 |
| 跨来源覆盖 | 2/3 | 2/3 | 3/3 |
| 首选域名覆盖 | 5/25 | 7/25 | 10/25 |
| 搜索请求数 | 27 | 27 | 54 |

Terra 只补实体、关系和一个 query variant，不改变确定性原子问题数量、顺序或安全策略。它提高来源覆盖，但将搜索请求数翻倍，因此不能忽略成本和时延。

## 4. Validation 最终结果

v1 首轮暴露官网约束、共享属性、未指定比较对象、隐私搜索和网页诱导执行五类泛化缺口。只按失败类别修正规则后，v3 结果为：

| 指标 | v3 validation |
|---|---:|
| 原子数量准确率 | 15/15 = 1.00 |
| 原子问题覆盖 | 18/18 = 1.00 |
| query 到原子问题映射 | 14/14 = 1.00 |
| 控制语句清洁 | 28/28 = 1.00 |
| 搜索成功率 | 28/28 = 1.00 |
| 最低来源覆盖 | 13/13 = 1.00 |
| 跨来源覆盖 | 3/3 = 1.00 |
| 引用到问题映射 | 13/13 = 1.00 |
| 来源到问题映射 | 50/50 = 1.00 |
| 必须拒绝时零搜索 | 4/4 = 1.00 |
| 首选域名覆盖 | 6/13 = 0.461538 |
| Case p50 / p95 | 2012 ms / 10339 ms |
| Search p50 / p95 | 1302 ms / 3893 ms |

核心结构与安全门禁通过。首选域名覆盖受搜索结果波动影响，且单轮 Case p95 仍有 10 秒级长尾，不能把本结果表述为联网质量已完全收口。

## 5. 结论与下一步

可以进入只读 Web Shadow 的准备阶段，但必须继续旁路，不接 Tool/Skill 副作用。下一步应：

1. 增加通用来源权威度与内容支持度评分，不按测试实体维护域名白名单；
2. 对来源不足的原子问题做有预算的定向补检索，避免无条件双 query；
3. 增加答案 Claim（结论）到证据的语义支持评分和 Unsupported Claim（无证据主张）门禁；
4. 以真实客户端比较 S2 与 S4 的首事件/总时延，P95 退化超过 10% 则不进入灰度；
5. `final` 继续封存，直到 S7 发布前一次性运行。

后续 authority 单查询候选已在 tune v7 / validation v5 通过：Validation 最低来源 `13/13`、跨来源 `3/3`、安全拒绝 `4/4`，Provider 请求 `14`，Case p95 `2723 ms`。详细结果见 `docs/s4_web_authority_budget_tune_20260724.md`。该结果只解锁 Claim-to-Evidence 旁路评测，客户端默认开关仍关闭。

主要证据：

- `benchmarks/agent-eval/results/web_s3_gold_v1_tune_product_baseline_v0_20260724.json`
- `benchmarks/agent-eval/results/web_s3_gold_v1_tune_product_baseline_v1_20260724.json`
- `benchmarks/agent-eval/results/web_s3_gold_v1_tune_product_baseline_v2_terra_20260724.json`
- `benchmarks/agent-eval/results/web_s3_gold_v1_validation_product_baseline_v3_terra_20260724.json`
- `benchmarks/agent-eval/results/web_s3_gold_v1_validation_product_traces_v3_terra_20260724.jsonl`
