# Go HTTP 路由库对比

## 标准库 net/http

Go 1.22 起增强了 ServeMux，支持方法匹配和路径参数。轻量但功能有限。

## Gin

最流行的第三方路由库。支持中间件链、参数绑定、校验和分组路由。性能优先。

## Echo 和 Fiber

Echo 提供类似功能但 API 略有差异。Fiber 仿 Express.js 风格，基于 Go 的 fasthttp 实现。
