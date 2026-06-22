# API 安全设计规范

## 认证

JWT 或 OAuth 2.0 Bearer Token。Token 带过期时间，过期后刷新。HTTPS 全程。

## 速率限制

按用户/IP 限流。关键接口（登录、注册）限流更严格。429 Too Many Requests。

## 输入验证

白名单而非黑名单。校验类型/长度/格式。拒绝意外输入。
