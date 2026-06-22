# Service Mesh 架构

## Sidecar 模式

在每个 Pod 中注入代理容器（Envoy），接管所有流量。应用无感知实现重试、超时、熔断和可观测性。

## Istio 组件

Pilot 下发路由规则，Mixer/Citadel 处理策略和证书，Envoy 做数据面。控制面和数据面分离。
