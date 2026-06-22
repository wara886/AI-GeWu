# Kafka 存储与分区策略

## 日志分段

partition 分多个 segment。segment 默认 1GB 或 1 周轮转。每个 segment 含 .log 数据、.index 偏移映射、.timeindex 时间索引。

## ISR 机制

In-Sync Replica 保持同步的副本。min.insync.replicas 控制最小同步数。Leader 挂时从 ISR 中选新 leader。

## 消费者重平衡

Eager Rebalance（全部停止）vs Cooperative（增量）。升级到 3.1+ 使用静态消费组（Static Membership）减少重平衡。
