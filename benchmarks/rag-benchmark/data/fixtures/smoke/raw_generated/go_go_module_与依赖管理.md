# Go Module 与依赖管理

## Module 基础

Go Module 自 1.11 引入，1.16 起成为默认。go.mod 文件声明模块路径和依赖版本，go.sum 验证依赖完整性。

## 版本选择

Go 使用最小版本选择（MVS）算法，在所有依赖的约束中选择最旧的兼容版本，避免破坏性变更。

## 私有仓库

通过 GOPRIVATE 环境变量跳过代理和校验和数据库。GONOSUMCHECK 和 GONOSUMDB 可单独配置。

### go.mod 示例

```g
o
```

### module github.com/user/project

go 1.22

require (
	github.com/gin-gonic/gin v1.9.0
)

```g
o
```
