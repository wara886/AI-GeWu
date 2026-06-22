# Agent 系统设计架构：从单轮到多轮

AI Agent 系统架构指 LLM 如何与环境（工具、记忆、知识库）交互以完成用户任务。AGI-saber 采用统一的 Agent 架构设计。

## 核心循环

Agent 的核心是一个循环：

1. **接收输入**：用户消息 + 系统上下文（记忆、偏好、当前状态）
2. **推理**：LLM 决定下一步动作（思考、调用工具、直接回答）
3. **执行**：如果决定调用工具，解析参数并执行
4. **观察**：工具返回结果作为观察
5. **循环或结束**：继续推理或输出最终答案

## Step Snapshot

每步的 (Thought, Action, Observation) 三元组被记录为 Step，支持事后调试和重放。

## ContextAssembler

ContextAssembler 负责在每轮对话前装配完整的系统上下文。它从多个 Source 中收集信息：

- **ProfileSource**：用户偏好和个性配置
- **RecallSource**：从长期记忆召回相关记忆片段
- **ToolStateSource**：已注册工具的状态
- **TaskMemSource**：当前任务执行进度
- **ConstraintsSource**：行为约束

## Schema 模式

Agent 支持 chat、tool、react、rag 四种 Schema，每种定义不同的 Slot 组合。Schema 的选择取决于当前任务类型和模型能力。
