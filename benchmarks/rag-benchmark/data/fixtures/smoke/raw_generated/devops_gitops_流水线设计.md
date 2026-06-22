# GitOps 流水线设计

## ArgoCD 工作流

Git 仓库是唯一真相源。ArgoCD 持续监控 Git 状态并同步到集群。自动/手动同步＋PreSync/Sync/PostSync hooks。

## 最佳实践

Git 分支与 K8s 环境一一对齐。main 分支对应生产环境。Git diff 提供回滚能力。kustomize/helm 模板化部署。
