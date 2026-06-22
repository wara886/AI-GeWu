# LLM Agent 工具调用和 Function Calling 机制

大语言模型 Agent 的核心能力之一是与外部工具交互。通过 Tool Use（也称 Function Calling），Agent 可以调用搜索引擎、数据库、API 等外部系统。

## 工具定义模式

工具定义通常包含名称、描述和参数 Schema。描述对模型选择工具至关重要：描述越准确，模型选对工具的概率越高。

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_rag",
            "description": "在知识库中搜索与查询最相关的文档片段",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索查询"}
                },
                "required": ["query"]
            }
        }
    }
]
```

## 调用流程

1. Agent 将用户输入 + 系统提示 + 工具定义发给 LLM
2. LLM 生成工具调用请求（JSON 格式）
3. Agent 解析参数，调用对应工具函数
4. 工具返回结果作为 Observation
5. Agent 将 Observation 发给 LLM 生成最终回答

## 关键设计

- 超时控制：每个工具调用应有独立 timeout，防止卡死
- 重试：对网络故障等临时错误应有指数退避重试
- 降级：工具不可用时，Agent 应能无中断继续工作
- 状态追踪：记录每个步骤的类型、内容和结果，支持调试

## 安全性

- 工具调用应在沙箱中执行
- 对文件系统操作和网络请求做白名单控制
- 敏感信息（API key、token）不应出现在工具调用日志中
