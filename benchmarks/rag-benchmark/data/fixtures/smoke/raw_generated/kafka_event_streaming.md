# Kafka 事件流在 AI 系统中的应用

Apache Kafka 是分布式事件流平台，以其高吞吐、持久化和容错性著称。在 AI Agent 系统中，Kafka 主要用于异步日志和事件驱动。

## 核心概念

- **Topic**：消息分类，类似数据库表
- **Producer**：发布消息到 topic
- **Consumer**：从 topic 订阅消息
- **Partition**：topic 的分片，实现并行处理
- **Offset**：消息在 partition 中的位置

## 在 Agent 中的使用

### 操作日志
所有 Agent 操作（工具调用、RAG 检索、对话）都发布到 Kafka topic，用于监控和调试。

```python
self.inf.publish_event("rag.ingest", json.dumps({"chunk_count": len(chunks)}))
```

### 异步处理
非紧急任务（如记忆 consolidate）通过 Kafka 异步触发，不阻塞用户对话。

## 与健康检测的集成

Agent 的健康检查 API 返回 Kafka 连接状态。Kafka 不可用时会打印警告日志但不影响核心对话功能，体现故障隔离原则。

## 为什么选择 Kafka

相比其他消息队列（如 RabbitMQ、Redis Pub/Sub），Kafka 的优势在于持久化和重放能力。如果消费端挂了，Kafka 保留消息直到消费成功为止，确保事件不丢失。
