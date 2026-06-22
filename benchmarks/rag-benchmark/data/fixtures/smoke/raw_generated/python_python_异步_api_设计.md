# Python 异步 API 设计

## 异步上下文管理器

__aenter__ 和 __aexit__ 替代 __enter__/__exit__。用于数据库连接、HTTP Session 等需异步初始化的资源。

## 异步迭代器

__aiter__ 和 __anext__ 替代 __iter__/__next__。处理分页 API 或流式响应时很有用。
