# 混沌工程实践

## 原则

在生产环境中最薄弱的环节引入故障。持续验证系统弹性。Chaos Monkey、Gremlin 等工具可自动注入故障。

## 常用实验

杀死随机 Pod、模拟网络延迟/分区、CPU 打满、磁盘写满。LitmusChaos 支持 Kubernetes 原生实验编排。
