# S4 Web 来源获取可重复性协议

日期：2026-07-26
状态：控制面已实现；v20 三连已执行并真实失败；确定性身份修正通过工程门禁，尚未获得新的独立 live 成绩。
上位计划：`docs/1x_stabilization_master_plan_20260722.md`、`docs/agent_intent_and_eval_plan.md`。
前置结论：Generalization Tune v2 的 v16-v19 未能在同一轮同时满足动态时效和通用权威门禁。

## 1. 目标

解决 Provider 排序波动与产品来源策略混在一起的问题。门禁要回答两个不同问题：

1. Provider 在一个明确观察窗口内返回了哪些原始候选；
2. 当前产品代码如何过滤、分类、重排并映射这些候选。

不得通过重复运行后挑选最好一轮、拼接多轮最佳原子结果或增加 Case/实体特判来过关。

## 2. 实现边界

- `internal/tools/web_source_acquisition.py` 只缓存 Tavily 的原始 `results`，不缓存生成答案、最终回答、权威分数或产品排序结果；
- 默认快照键由公开 Provider 端点和完整请求 payload 计算；Agent 评测可传入由“原请求 + 原子问题 + 检索阶段”生成的稳定 `request_identity`，此时检索 query 不参与身份键，但请求形状仍参与隔离；
- 稳定身份不会掩盖真实请求：快照同时保存实际采集 payload 及 SHA-256，回放 query 变化时 trace 必须写入 `source_replay_request_changed=true`；API Key 永不进入快照，端点中的用户信息、query 和 fragment 会被删除；
- 每份快照记录 request/response SHA-256、采集时间、过期时间、动态事实标记和快照完整性哈希；
- 动态查询和静态查询使用不同 TTL；客户端默认分别为 120 秒和 900 秒，重复性评测可显式使用 1800 秒观察窗口；
- 过期、篡改或格式错误的快照拒绝使用；缓存读写失败时 fail-open，继续使用真实 Provider 结果；
- 失败响应不缓存，快照文件权限为 `0600`，目录位于 Git 忽略的 `.cache/`；
- `AGI_WEB_SOURCE_CACHE_ENABLED` 默认 `false`，不改变当前客户端联网行为。

## 3. 三次运行门禁

使用同一 Tune 数据集、相同代码与策略哈希、相同参数和一个全新的空缓存目录连续运行三次：

- 第 1 次必须包含 `live_snapshot`，用于建立观察窗口；
- 第 2、3 次必须包含 `cache_snapshot`，证明使用相同原始候选重新执行产品策略；
- 三次 `dataset_sha256`、`source_acquisition_config_sha256` 和 baseline evaluator SHA-256 必须一致；
- 每个 Case/原子问题的来源 URL 集合必须 100% 一致；
- 原子拆分、映射、最低来源、权威、动态时效、跨来源、安全 no-search 等有样本指标必须全部为 100%；
- 每轮 Case p95 不超过 4000 ms，且不能有 Provider/Search failure；
- 任一条件失败都不允许运行旧 S3 validation regression。

稳定性门禁由 `scripts/eval_web_source_stability.py` 实现。它拒绝 `final` 报告，并始终写入
`final_split_executed=false`。

## 4. v20 实际执行结果

v20 使用全新目录并按本协议完成 run1、run2、run3：

| 运行 | Case p95 | Provider 请求 | 缓存命中 | 新快照 |
|---|---:|---:|---:|---:|
| run1 | 4464 ms | 64 | 0 | 60 |
| run2 | 2678 ms | 13 | 49 | 9 |
| run3 | 1635 ms | 10 | 53 | 6 |

- 三轮全部质量指标均为 100%；动态时效 `15/15`，通用权威 `47/47`；
- run1 p95 `4464 ms > 4000 ms`；
- 来源集合 exact `97/112 = 86.6071%`，Mean Jaccard `0.905952`；
- 最终 `status=fail`，旧 S3 validation 未运行，final 未执行。

根因不是 Key 池不可用，而是同一原子问题在三轮产生不同模型检索改写，导致完整 payload 缓存键
漂移。典型类别包括 Docker `depends_on`、EU AI Act、Census Day、GitHub Actions 和 PostgreSQL
版本查询。不得从这些 Case 提取实体特判。

## 5. v20 后修正与验收

- `chat_json()` 支持单次温度覆盖，联网结构化分解固定为 `temperature=0`；
- 用户原子问题始终是首查，模型补全只作为条件重试，不再因 `it/its` 自动换到首位；
- Agent 为原请求、原子问题 ID、原子问题正文和检索阶段生成稳定身份；
- 快照 schema v2 使用稳定身份加请求形状作为键，同时保留实际请求与哈希；
- 新回归覆盖等价改写命中、回放请求变化 trace、零温度和原问题首查。

当前验收：

- 来源快照、稳定身份与产品 trace 定向测试：通过；
- Web baseline 与稳定性 grader 定向测试：通过；
- Python 全量：`665 passed`；
- Agent Eval 全量：`164 passed`；
- `git diff --check`：通过；
- 临时端口 `/readyz=200`、五项依赖 connected、`CLIENT_SMOKE_OK`；
- 10 个 Tavily Key 真实 HTTP 200；568 个跟踪文件真实密钥扫描 0 命中。

这些结果只证明修正满足确定性合同和当前工程回归，不证明 Generalization Tune 已稳定通过。独立来源
身份 Regression v1 已冻结并 `12/12 pass`、网络请求 0。不得直接重跑 v20；下一步预冻结新的未见
live canary，审核查询、预算和三连门禁后才执行。在此之前不运行旧 S3 validation，不创建 Holdout v3，
不读取或运行 final。
