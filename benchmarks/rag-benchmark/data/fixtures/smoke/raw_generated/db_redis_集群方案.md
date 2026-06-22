# Redis 集群方案

## Redis Cluster

数据分 16384 个 slot，分布在多个节点上。客户端可直连任意节点，节点间通过 gossip 协议交换元信息。不支持多键事务。

## Redis Sentinel

提供高可用。Sentinel 集群监控主节点，主故障时自动选举新主。客户端通过 Sentinel 获取当前主节点地址。
