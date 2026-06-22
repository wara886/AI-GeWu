# 图数据库选型对比

## Neo4j

原生图存储，Cypher 查询。事务支持、完备 ACID。企业级商用许可。社区版单机最大 340 亿节点。

## JanusGraph

开源分布式图数据库。后端 HBase/Cassandra/ES。兼容 TinkerPop 和 Gremlin。适合超大规模图。

## Nebula Graph

国产分布式图数据库。三引擎（Raft 一致性+NBP 协议+KV 分离）。Cypher 兼容。架构 Milvus-like 存算分离。
