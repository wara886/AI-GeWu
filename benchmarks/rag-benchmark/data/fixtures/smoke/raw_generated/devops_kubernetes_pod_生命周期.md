# Kubernetes Pod 生命周期

## Pod Phase

Pending → Running → Succeeded/Failed。Init 容器、ReadinessProbe、LivenessProbe 影响 Pod 状态转换。

## 优雅终止

Pod 删除时 1) 执行 preStop hook 2) SIGTERM 发送主进程 3) 等待 terminationGracePeriodSeconds（默认 30s）4) SIGKILL。
