# MCP 协议：模型上下文协议详解

Model Context Protocol（MCP）是 Anthropic 提出的开放协议，用于标准化 LLM 应用程序与外部工具和数据源的交互方式。MCP 类似于 USB 协议的思想——定义一套标准接口，使任何 MCP 客户端都可以连接任何 MCP 服务器。

## 核心架构

MCP 采用客户端-服务器架构。AI Agent 作为 MCP 客户端，通过 HTTP 请求调用远程 MCP 服务器暴露的工具。

```
Agent (MCP Client) --HTTP POST--> MCP Server
    |                                   |
    | 注册工具名称/描述/参数              | 执行具体操作并返回结果
    |<----- JSON 响应 -------------|
```

## 工具注册

Agent 动态注册 MCP 工具，每个工具包含名称、描述、参数列表和 endpoint 地址：

```json
{
  "name": "search_code",
  "description": "搜索代码库中的相关文件",
  "endpoint": "http://code-server:8080/mcp/search",
  "params": [{"name": "query", "type": "string", "required": true}]
}
```

## 实现要点

- 每个工具应有独立的 endpoint，支持不同服务的独立部署和扩缩
- 工具调用应设置超时（默认 30 秒），防止 Agent 被慢工具阻塞
- 失败时应自动降级，告知用户该工具不可用而非中断整个流程
- 工具注册支持运行时动态添加，无需重启 Agent

## 与 Function Calling 的关系

MCP 和 OpenAI Function Calling 目标相似但不同：MCP 是开放协议，Function Calling 是 OpenAI 的 API 特性。MCP 的优势在于跨平台、跨厂商的互操作性。
