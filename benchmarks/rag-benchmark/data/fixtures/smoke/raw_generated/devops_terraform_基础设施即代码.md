# Terraform 基础设施即代码

## 声明式配置

Terraform 用 HCL 声明期望状态。plan 预览变更，apply 执行。state 文件保存当前状态用于 diff。

## 模块化

module 复用基础设施组件。inputs/outputs 定义接口。远程 backend（S3/PG）存储 state，支持团队协作。
