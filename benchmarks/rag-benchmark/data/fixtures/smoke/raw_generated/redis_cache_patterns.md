# Redis 缓存模式与最佳实践

Redis 是内存数据库，因其高性能和丰富的数据结构成为缓存层的事实标准。在 AI Agent 系统中，Redis 可用于会话状态缓存和 LLM 响应缓存。

## 常用缓存模式

### Cache-Aside
应用程序先从 Redis 读数据，没有则从数据库读取并写入缓存。这是最常见的模式，适合读多写少的场景。

### Write-Through
写入数据库时同步写入 Redis。保证缓存一致性，但增加写延迟。

### Write-Behind
写入数据库后异步更新 Redis。性能好但存在数据不一致窗口。

## 数据类型选择

- String：简单 KV，如用户偏好设置
- Hash：对象缓存，如会话元数据
- Sorted Set：排行榜/优先级队列
- List：消息队列
- Expire：设置 TTL 自动过期，防止缓存膨胀

## AI Agent 中的应用

Agent 系统的记忆管理可以用 Redis 辅助：短期记忆用 List 维护滑动窗口，长期记忆用 Sorted Set 按重要性排序。但真实场景下更常用的是向量数据库和图数据库来做持久化记忆存储。

## Redis 与 PostgreSQL 的配合

Redis 作为热数据缓存层，PostgreSQL 作为持久层。较少的配置更新走 Redis，重启后从 PG 恢复。这种冷热分离架构平衡了性能和可靠性。
