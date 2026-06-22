# 基于 FastAPI 的 AI Agent 服务部署

FastAPI 是 Python 生态中最受欢迎的现代 Web 框架之一，基于 ASGI 标准，天然支持异步请求处理。AGI-saber 使用 FastAPI 作为 Agent 的 HTTP 接口层。

## 路由设计

Agent 服务的典型 API 路由包括：

- `GET /health` — 健康检查，返回各组件连接状态（Milvus、PostgreSQL、Elasticsearch、Kafka）
- `POST /api/chat` — 核心对话接口，接收用户消息并返回 Agent 回答
- `POST /api/rag/query` — 单独的 RAG 检索接口，返回检索结果而不走完完整 Agent 链路
- `POST /api/upload` — 文件上传和知识库入库
- `POST /api/tools/mcp` — 动态注册 MCP 工具
- `GET /api/memory` — 查看当前记忆状态

## CORS 和中间件

开发阶段使用通配符 CORS，生产环境应收紧到具体域名。FastAPI 中间件的执行顺序是逆序注册的，需要注意。

## 静态文件服务

对于前端 SPA（单页应用）部署，FastAPI 的 StaticFiles 可以挂载前端构建产物。如果前端目录不存在，应优雅降级而非崩溃。

## 错误处理

所有路由应用 try-except 包装，对内部错误返回 500 和错误详情而非让框架返回默认 HTML 错误页。对已知错误类型（如文件不存在、参数缺失）返回明确的 HTTP 异常。

## 依赖注入

FastAPI 的 Depends 机制可用于注入 Infrastructure 和 Config 实例，使路由处理函数保持干净。
