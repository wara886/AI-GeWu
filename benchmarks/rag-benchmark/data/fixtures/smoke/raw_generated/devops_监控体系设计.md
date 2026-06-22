# 监控体系设计

## 指标四象限

Google SRE 黄金指标：延迟、流量、错误数、饱和度。RED 方法（Rate/Errors/Duration）用于微服务监控。

## Prometheus + Grafana

Pull 模型采集指标。Alertmanager 管理告警路由和静默。Grafana 可视化，支持 SQL/PromQL/LogQL 混合查询。
