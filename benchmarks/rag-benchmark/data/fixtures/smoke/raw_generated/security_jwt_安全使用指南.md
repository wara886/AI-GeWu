# JWT 安全使用指南

## 结构

Header.Payload.Signature。Header 包含算法（alg）和类型（typ）。Payload 含 Claims（iss/sub/exp/iat 等）。

## 常见漏洞

alg=none 攻击：服务端未校验算法使攻击者伪造 token。密钥泄露：HS256 共享密钥泄露可伪造任意 token。

## 安全建议

使用 RS256/ES256 非对称算法。设置合理 exp（不超过 1 小时）。不在 Payload 中存储敏感信息。
