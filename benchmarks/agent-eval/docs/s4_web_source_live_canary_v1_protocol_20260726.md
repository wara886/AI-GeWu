# S4 Web 来源 Live Canary v1 协议

日期：2026-07-26
状态：预冻结，尚未执行
上位协议：`s4_web_source_repeatability_protocol_20260726.md`、`s4_web_source_identity_regression_v1_20260726.md`。

## 1. 目的与边界

本 Canary 只验证 v20 后的来源身份修正能否在一组未见问题上同时满足来源质量、缓存回放、延迟和
Provider 请求预算。它不是新的 Tune，不替代旧 S3 validation，不读取或运行任何 final，也不评估最终
答案生成。

Canary 通过只允许进入真实客户端 Intent Shadow（意图旁路）阶段；不能直接开启客户端 Web 实验开关，
不能接管执行路由，也不能解锁 Tool/Skill 副作用。Canary 失败时保留唯一结果，禁止修改题目后重跑；失败
只阻塞 Web 受控接管，不阻塞不改变执行结果的路由 Shadow。

## 2. 冻结数据

- 数据：`data/frozen/web_source_live_canary_v1_7.jsonl`；
- Split：`validation`，共 7 个 Case、11 个原子问题；
- 范围：官方静态事实、动态支持窗口、跨来源、负向约束与 no-search；
- 数据 SHA-256：`a06e2bd9f536ec5037ce6d4a3db12a9076ce0b51c9c8e98456e691abd85db24b`；
- 新颖性报告：`results/web_source_live_canary_v1_novelty_20260726.json`；
- 参考范围只含既有非 final Web 数据，共 90 条；阈值 `0.55`；结果无精确或近重复，最高相似度
  `0.352941`。

## 3. 冻结实现与参数

- Product Web evaluator SHA-256：`8a5ecf507e07941a1c4120cce4a8a74f0633b328327bb91452c4446e2a098b40`；
- 来源稳定性 grader SHA-256：`cb61e781a1d7be8ae8ea1b2ca54ef51d9d6e7169f8efe7554fa967da2f3ff0fb`；
- Agent SHA-256：`901843d13e1ab58adb3f4662e74245b23151cba9541b31064a045fc8e3656d93`；
- Tool SHA-256：`780ef291b7c72b6309f10bfa8847d1b5ab1a5ae592d25d4503e9de4f3b525349`；
- 来源采集 SHA-256：`5e3ba6b58f1b9ab1470cce9874870adf5b8425d42b9a8a5f7d6f0ee4a63163fb`；
- 来源策略 SHA-256：`40d18b2f11b385775bd84ad1e3d218031dec91b4a11c23c639a25949732c6924`；
- 分解模式：`configured-model`；
- `authority_budget_enabled=true`；
- `conditional_retry_enabled=true`；
- `source_cache_enabled=true`；
- 动态与静态 TTL 均固定为 1800 秒；
- 使用全新的空缓存目录 `.cache/web_source_live_canary_v1_20260726`；
- 连续执行 run1、run2、run3，不在中间改代码、配置、数据或缓存目录。

## 4. 预冻结门禁

三轮必须同时满足：

1. `STRICT_METRICS` 中所有有样本指标均为 100%；
2. 每轮 Case p95 不超过 4000 ms，且没有 Provider/Search failure；
3. 每个 Case/原子问题的来源 URL 集合 100% 一致，Mean Jaccard 为 1.0；
4. run1 至少建立一个 `live_snapshot`，Provider 请求不超过 16；
5. run2、run3 均至少命中一个 `cache_snapshot`，每轮 Provider 请求不超过 4；
6. 三轮数据、采集配置与 evaluator 哈希一致；
7. `answer_model_called=false`、`final_split_executed=false`。

任一门禁失败即记为 Canary 失败。不得选择最佳轮次、拼接来源或降低冻结阈值。

## 5. 执行后裁决

- 通过：关闭 Canary 缓存，保持四个客户端 Web 实验开关默认关闭，进入 `war` 账号真实路由 Shadow；
- 失败：记录通用失败类别，只允许在新的开发 Regression 上修复；Web 受控接管继续禁止；
- 无论结果如何，下一阶段都不得把内部 Planner 轨迹直接展示给普通用户。
