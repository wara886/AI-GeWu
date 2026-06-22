# Kubernetes HPA 和 VPA

## HPA 自动水平扩缩

基于 CPU/内存/Prometheus 自定义指标。targetAverageUtilization 控制目标负载。冷却窗口（--horizontal-pod-autoscaler-sync-period）防震荡。

## VPA 垂直扩缩

自动调整 Pod 资源请求。VPA Updater 会驱逐 Pod 使更改生效。和 HPA 不可同时作用于 CPU/内存指标。
