# Agent Eval 固定事实手册

## Aegis 发布协议

- 回滚证据码：`AEGIS-RB-251`。
- 触发阈值：连续 5 分钟错误率达到 `2.5%`。
- 标准回滚命令：`orionctl rollback --to stable`。

## Helios 缓存策略

- 默认 TTL：`37 分钟`。
- 刷新窗口：`11 分钟`。
- 审计标识：`HELIOS-CACHE-3711`。

这些值仅用于本地 Agent Eval，不代表任何真实生产系统配置。
