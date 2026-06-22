# Prometheus 配置与告警规则

## 指标类型

Counter（累加）、Gauge（可变）、Histogram（分位）、Summary（滑动分位）。histogram_quantile 函数计算 P99。

## Recording Rules

预先计算高频查询的指标。降低 PromQL 复杂度和计算开销。name 命名规范：level:metric:operations。

## Alerting Rules

for 设置告警持久时间消除抖动。severity 标签分级（critical/warning/info）。group_wait/group_interval/routes 配置。
