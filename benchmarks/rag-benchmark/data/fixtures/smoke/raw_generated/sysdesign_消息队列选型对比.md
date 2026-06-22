# 消息队列选型对比

## Kafka

高吞吐（百万级/秒）、持久化、分区有序。适合日志收集、事件流、大数据管道。

## RabbitMQ

支持 AMQP、灵活的路由（直连/主题/扇形）。Erlang 实现，延迟低。适合业务消息。

## Pulsar

存算分离架构。支持多租户和 Geo-Replication。BookKeeper 存储层保证可靠性。比 Kafka 更云原生。
