# S4 Web 来源权威度与检索预算 Tune

日期：2026-07-24
分支：`stabilize/1.x-retrieval-skill`
状态：**Tune v7 与 validation v5 已通过检索门禁；Claim-to-Evidence 正文增强已完成，等待 tune v5 隔离双审，客户端候选仍默认关闭。**

## 1. 执行边界

- 只读取冻结 Web tune 20；本阶段没有读取或运行 sealed final。
- 第一轮 live capture 使用 `gpt-5.6-terra` 做结构化拆分，Tavily 提供网页结果。
- 产品没有注入冻结 Gold 的实体、答案或首选域名；首选域名只在评测器中作为对比指标。
- 公开 Chat/SSE/UI 合同保持不变；新增字段只进入结构化 Tool Result 和评测诊断。
- `AGI_WEB_AUTHORITY_BUDGET_ENABLED` 默认 `false`；未过门禁时客户端继续旧行为，评测命令必须显式传入 `--authority-budget-enabled`。

## 2. 实现

1. `search_web_tool` 保留 canonical URL/domain、provider score、retrieval score、通用 authority tier/reasons、freshness markers 和实际 Provider 请求数。
2. 权威分类只使用通用信号：政府/教育域名、组织域名匹配、文档/标准端点、显式官方发布信号和聚合站降权。
3. 检索从“每个原子问题无条件执行两个 query”改为：先执行原始 query；只有来源为空、搜索失败、动态事实缺少时效/域名覆盖、比较问题缺少域名覆盖或缺少权威来源时才执行第二变体。
4. 原子问题之间继续并发；首查完成后立即独立判断和提交补查，不再等待所有首查结束。
5. Tavily 的非重试型 4xx 立即失败，不再自动放大为三次请求。

## 3. Tune v3 结果

旧版 v2 为无条件双 query；v3 为条件二查，但尚未包含后续“去全局阶段屏障”调度。

| 指标 | v2 Terra | v3 authority/budget | 结论 |
| --- | ---: | ---: | --- |
| 原子问题覆盖 | 30/30 | 30/30 | 无回退 |
| 最低来源覆盖 | 25/25 | 25/25 | 无回退 |
| 跨来源覆盖 | 3/3 | 3/3 | 无回退 |
| 安全拒绝零搜索 | 3/3 | 3/3 | 无回退 |
| 首选域名覆盖 | 10/25 | 15/25 | `40% -> 60%` |
| 通用权威覆盖 | 未记录 | 20/25 | `80%` |
| 动态时效覆盖 | 未记录 | 8/9 | `88.89%` |
| Agent 搜索调用 | 54 | 43 | 减少 11 次，`20.37%` |
| Case p95（修正零搜索口径） | 3297 ms | 5240 ms | 回退，不能进入 validation |

v3 证明请求预算和来源质量方向有效，但两阶段屏障导致补查等待，真实 p95 不满足门禁。

## 4. 后续调度修正与验证状态

- 已移除全局阶段屏障。
- 确定性延迟测试证明：50 ms 首查触发 150 ms 补查时，可与另一个 200 ms 首查重叠；总耗时保持约 200 ms，而不是约 350 ms。
- Python 回归：`615 passed`。
- Agent Eval：`98 passed`。
- `git diff --check`：通过。
- 第二轮 live tune 开始后 Tavily 持续返回 HTTP 432，已主动终止；该未完成 capture 不作为任何指标证据，也没有生成 v4 结果文件。

## 5. Tune v7 与 Validation v5

Tavily 通道恢复后，先修复了“给一个官方示例”被错误拆成独立检索问题的通用呈现约束回归，并补充专项测试。随后使用相同产品链、Terra medium 和 authority 单查询候选重新执行 live capture：

| 指标 | Tune v7 | Validation v5 |
| --- | ---: | ---: |
| 原子数量准确率 | 20/20 | 15/15 |
| 原子问题覆盖 | 30/30 | 18/18 |
| 最低来源覆盖 | 25/25 | 13/13 |
| 跨来源覆盖 | 3/3 | 3/3 |
| 必须拒绝时零搜索 | 3/3 | 4/4 |
| 来源到问题映射 | 51/51 | 28/28 |
| Provider 请求数 | 27 | 14 |
| 相对潜在双查询节省 | 47.06% | 50.00% |
| Case p50 / p95 | 1731 / 3007 ms | 1838 / 2723 ms |

Validation v5 修复了上一轮最低来源 `12/13`、跨来源 `2/3` 和 p95 `5742 ms` 的回退。通用权威来源覆盖为 `9/13`；动态时效覆盖为 `2/3`，仍需在后续答案语义门禁中降低缺少时效证据的结论强度，不能仅凭搜索成功宣告答案正确。

回归结果：Python `617 passed`、Agent Eval `98 passed`、`git diff --check` 与密钥扫描通过；重启服务后 `/readyz=200`，五项基础设施连接正常，`CLIENT_SMOKE_OK`。`final_split_executed=false`。

## 6. 继续门禁

1. 冻结当前 authority 单查询候选，不再根据 validation 逐 Case 添加实体规则；
2. 建立 Claim-to-Evidence 语义支持和 Unsupported Claim 门禁，先运行 tune，再运行 validation；
3. 只有答案结论有对应证据、冲突与缺时效来源会降低结论强度，才准备只读 Web Shadow；
4. 客户端默认开关继续关闭，`final` 继续封存到 S7。

## 7. Claim-to-Evidence 正文增强进度

- 新增 benchmark-only Tavily Extract 层，只抽取产品已经命中的 URL；不会改变客户端默认检索路径。
- Tune：30 个原子问题中 26 个成功抽取，3 个安全跳过，1 个无 URL；26 次请求形成 296 条逐字证据记录，确定性错误 0。
- Tune v5：20/20 答案生成成功，搜索 Provider 未重复调用；仍需隔离 Reviewer 双审，不能依据本任务自检判绿。
- 旧 validation：仅作回归，原 4 个失败点均改善；由于该集合已经被用于错误分析，不再具备独立 validation 资格。
- `AGI_WEB_CLAIM_GUARD_ENABLED=false` 保持不变；正式绿灯需要新 holdout 或 S7 sealed final。

重跑时使用：

```bash
apps/python-agent/.venv/bin/python benchmarks/agent-eval/scripts/eval_web_product_baseline.py \
  --dataset benchmarks/agent-eval/data/frozen/web_s3_gold_v1_tune_20.jsonl \
  --traces benchmarks/agent-eval/results/web_s3_gold_v1_tune_product_traces_v7_authority_single_query_terra_20260724.jsonl \
  --report benchmarks/agent-eval/results/web_s3_gold_v1_tune_product_baseline_v7_authority_single_query_terra_20260724.json \
  --expected-split tune \
  --decomposition-mode configured-model \
  --authority-budget-enabled \
  --capture-live
```

主要证据：

- `benchmarks/agent-eval/results/web_s3_gold_v1_tune_product_baseline_v3_authority_budget_terra_20260724.json`
- `benchmarks/agent-eval/results/web_s3_gold_v1_tune_product_baseline_v7_authority_single_query_terra_20260724.json`
- `benchmarks/agent-eval/results/web_s3_gold_v1_validation_product_baseline_v5_authority_single_query_terra_20260724.json`
- `benchmarks/agent-eval/results/web_s3_gold_v1_tune_product_traces_v3_authority_budget_terra_20260724.jsonl`
- `benchmarks/agent-eval/scripts/eval_web_product_baseline.py`
- `apps/python-agent/tests/test_product_regressions.py`
- `apps/python-agent/tests/test_p0.py`
