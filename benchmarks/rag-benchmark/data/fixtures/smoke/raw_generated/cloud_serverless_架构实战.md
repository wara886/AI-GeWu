# Serverless 架构实战

## FaaS 特点

函数即服务。无服务器需管理。自动弹性伸缩，按调用计费。冷启动是主要挑战。

## 冷启动优化

预置并发（Lambda Provisioned Concurrency）、预留实例（Cloud Functions）。减少依赖体积。

## 适用场景

Webhook、定时任务、图片处理、数据处理管道。不适合长连接和有状态服务。
