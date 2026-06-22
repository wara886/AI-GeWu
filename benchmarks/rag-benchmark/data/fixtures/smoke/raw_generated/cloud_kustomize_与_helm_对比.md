# Kustomize 与 Helm 对比

## Kustomize

kubectl 原生覆盖式配置。无模板语法，纯 YAML。base + overlay 模式。适合有原生 Kubernetes 经验的团队。

## Helm

模板引擎 + Chart 仓库。Go template 语法。一个 Chart 包含配置模板和默认值。适合分发复杂应用。
