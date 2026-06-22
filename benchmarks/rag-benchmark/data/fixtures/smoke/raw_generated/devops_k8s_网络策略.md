# K8s 网络策略

## Ingress/Egress 规则

Pod 层级防火墙。默认拒绝所有，最小化白名单。podSelector/namespaceSelector 控制通信。

## 策略排序与日志

多项策略逐条应用且并集生效。Cilium Hubble 可视化网络策略效果。策略日志定位误拦截。
