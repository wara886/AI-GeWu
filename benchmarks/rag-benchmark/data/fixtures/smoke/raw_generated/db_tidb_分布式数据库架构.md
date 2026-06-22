# TiDB 分布式数据库架构

## 存算分离

TiDB 层 SQL 解析优化，TiKV 层 KV 存储，PD 层元数据管理。TiKV 基于 Raft 一致性（Multi-Raft Group）。

## 水平扩展

TiDB 和 TiKV 均可独立扩缩。Auto-increment 跨节点不可靠。推荐使用 Snowflake 等分布式 ID。分布式事务两阶段提交（Percolator 模型）。
