# S4.1 Intent Planner Shadow 验收基线

日期：2026-07-24
分支：`stabilize/1.x-retrieval-skill`
提交基线：`df9f444` 之后的未提交工作树
结论：**S4.1 Shadow 接入通过；默认关闭；不得据此切换客户端路由。**

## 1. 接入边界

- 开关为 `AGI_INTENT_SHADOW_ENABLED`，默认 `false`。
- 关闭时不调用 Planner、不生成 Shadow payload、不写入 runtime snapshot。
- 开启时仅旁路运行确定性 Planner，不修改 `mode`、路由、工具、检索、答案或 SSE/前端合同。
- 公开 `/api/chat` 响应不包含 `intent_shadow`。
- 诊断只通过登录 owner 可访问的 `/api/tasks/{task_id}/trace` 返回。
- 不保存原始 query、原子任务文本、自由文本 override 或工具名；仅保存 query SHA-256/字符数、受控枚举、计数、依赖、约束、确认/上下文标志、耗时和 planned/actual 对比。

## 2. 自动门禁

- Shadow 专项：`11 passed`。
- Python 全量：`602 passed`。
- 覆盖默认关闭、显式开启、缺失 `cfg` 兼容、禁用时 Planner 零调用、公开响应合同、snapshot/trace、原始 query 隔离和不可信 request context 脱敏。

## 3. 真实 HTTP A/B

使用同一代码、同一显式工具请求，分别启动：

- A：`AGI_INTENT_SHADOW_ENABLED=false`
- B：`AGI_INTENT_SHADOW_ENABLED=true`

公开响应的 `answer`、`mode`、`tool_call`、`search_results` 完全一致；两组公开响应均无 `intent_shadow`。安全白名单均拒绝同一个未允许命令，说明 Shadow 没有绕过既有安全策略。

- A 组 trace：无 `intent_shadow`。
- B 组 trace：有脱敏 `intent_shadow`，`planned_routes=[tool]`、`actual_routes=[tool]`、`route_comparison=match`。
- B 组 trace 不含原始 query；本次 Planner 耗时 `2.422 ms`。
- A/B 临时登录用户在验收结束后已通过账户删除接口清理。

## 4. Validation-only 性能样本

数据：冻结的 `intent_s3_gold_v1_validation_30.jsonl`，未读取 sealed final。30 条用例重复 100 轮，共 3000 次：

| 指标 | 结果 |
|---|---:|
| planner status | 3000/3000 ok |
| p50 | 0.029 ms |
| p95 | 0.044 ms |
| p99 | 0.051 ms |
| max | 2.439 ms |
| mean | 0.032 ms |

该结果只衡量本地确定性 Planner 的计算耗时，不代表完整 HTTP、模型、RAG、Web 或客户端 p95。

## 5. 继续与禁止事项

S4.1 是正向且可回退的旁路改动，可以进入 S4.2 tune-only Planner 修正。后续仍须遵守：

- 只用 tune 集定位规则缺口；validation 用于阶段复测；final 继续封存。
- S4.2 不接管执行，不改变客户端可见行为。
- Planner 质量达到绿灯前，不进入只读 `chat/rag/web` 受控执行。
- Tool/Skill 等副作用路由最后接入，并保留强制确认与安全 veto。
