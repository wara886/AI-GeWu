# S4 Web 来源身份 Regression v1

日期：2026-07-26
状态：冻结并通过确定性基线；不访问网络，不代表 live 泛化通过。
上位协议：`s4_web_source_repeatability_protocol_20260726.md`。

## 目标

在再次使用 Tavily 前，先证明 v20 后的稳定身份修正满足明确边界：

- 同一原子任务的等价中英文检索改写复用同一原始候选快照；
- 相同请求回放不会误报 query 变化；
- 不同任务、不同检索阶段、不同 Provider 端点必须隔离；
- `max_results`、`search_depth`、`include_domains` 等请求形状变化必须隔离；
- 未提供稳定身份时继续保持完整 payload 身份语义；
- TTL 到期和快照篡改必须 fail closed；
- 回放发生 query 改写时必须留下 `source_replay_request_changed` 审计字段。

## 数据与边界

- 数据：`data/frozen/web_source_identity_regression_v1.jsonl`；
- 规模：12 条，仅有 `split=regression`；
- 输入均为合成请求与 `example.test` 夹具，不读取 S3 validation、Holdout 或 final；
- 评测器：`scripts/eval_web_source_identity.py`；
- 执行过程使用临时目录和合成 Provider 响应，网络请求固定为 0；
- 此 Suite 只评价缓存身份、完整性和 provenance，不评价来源质量或最终答案。

## 绿灯

- 12/12 Case 通过；
- `network_requests=0`；
- `final_split_executed=false`；
- 非 `regression` split 被拒绝；
- 任一观察值与冻结期望不同即整体失败。

实际基线为 `12/12 pass`、`network_requests=0`、`final_split_executed=false`。数据集 SHA-256 为
`876e4874958116dbd89cceeba4f7ce6fad340b1951b01d0ee3155fd990a090f9`，冻结清单位于
`data/frozen/web_source_identity_regression_v1_manifest_20260726.json`。

## 后续边界

通过本 Suite 只允许进入新的未见 live canary 设计，不允许直接重跑 v20，也不解锁旧 S3 validation、
Holdout v3、final 或客户端 Web 实验开关。新的 live canary 必须使用新问题、新缓存目录和预冻结预算，
并继续报告三次来源集合 exact、质量门禁、p95、Provider 请求与 Key 轮换计数。
