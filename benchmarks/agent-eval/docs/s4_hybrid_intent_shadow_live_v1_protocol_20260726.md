# S4 Hybrid Intent Shadow Live v1 验收协议

日期：2026-07-26

## 1. 目标

验证结构化 Hybrid Planner 能在真实认证 HTTP 请求完成后异步运行，并将结果写入 owner 范围内的任务 Trace，同时满足：

- 旧路由继续实际执行；
- 不改变公开 Chat/SSE/UI 合同；
- 不增加公开回答等待 Hybrid Planner 的时间；
- 不在 Shadow 中保存 query 正文或 `source_quotes`；
- Token 与费用进入独立 usage 类型；
- 超时、合同错误、队列满和服务重启均只影响 Shadow，不影响用户回答。

## 2. 方法学说明

本协议是在同日真实 Live 完成后补写的证据冻结，不是预注册盲测协议。因此该 Live 只能证明异步接入、隔离、用量与回写链路可用，不能作为 Planner 泛化质量分，也不能解锁路由接管。质量判断继续以冻结 Intent Gold、24 条客户端路由回归和后续 `war` 真实分歧为准。

## 3. 固定边界

- 仅复杂或含糊请求触发 Hybrid Planner；单意图明确请求不产生额外模型调用。
- 目标模型使用独立 Client、单 Worker 和有界队列。
- 终态任务快照先保存，随后才提交异步 Planner。
- 客户端显式 RAG/Web、selected tools、图片上下文、no-network veto、RAG unavailable、确认门和全局约束继续由确定性规则控制。
- 四个 Web 实验开关保持关闭。
- 不运行旧 Web validation、Holdout 或任何 sealed final。

## 4. 必须满足的断言

1. 公开请求成功，公开响应中不存在 `intent_shadow`。
2. 公开响应返回后，owner Trace 的 Hybrid 状态从 `scheduled` 进入明确终态。
3. Hybrid 模型时延不计入公开回答时延，不改变旧路由实际执行结果。
4. Trace 中 query 正文和 `source_quotes` 泄漏均为 0。
5. 恰好写入一条 `hybrid_intent_shadow` usage 事件，输入与输出 Token 均大于 0。
6. 临时用户、快照、run 和 usage 在清理后均为 0。
7. 优雅停机将所有在途项写为 `service_interrupted` 且只回调一次；服务启动时将硬中断遗留的 `scheduled` 修复为 `service_interrupted`。

## 5. 接管边界

通过本协议只允许 `war` 单 owner Shadow 采集，不允许 Hybrid Planner 改变执行路由。只有真实 `partial/mismatch` 经人工仲裁、形成脱敏 private regression，并在 Intent tune/validation、24 条客户端路由集和客户端黑盒上无回退后，才评估只读 `chat/rag` 小流量接管。Web、Tool 和 Skill 仍需独立门禁。
