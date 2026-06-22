# RAG System Prompt 设计原则

RAG 系统中，System Prompt 决定了 LLM 如何使用检索到的上下文来生成答案。好的 Prompt 设计能显著提升回答质量。

## 核心指令

System Prompt 应明确告诉模型三条原则：

1. **仅基于上下文回答**：不要编造不存在的知识。如果上下文中没有相关信息，坦诚告知用户"我在知识库中没有找到相关内容"
2. **引用出处**：回答时应引用来源片段，便于用户验证
3. **保持专业**：技术问答应准确、简洁，避免冗余

## 上下文裁剪

当检索结果超过 LLM 上下文窗口时，需要按相关性裁剪。策略包括：优先引入高相关片段、丢弃低分结果、对长片段做二次切分。

## Schema 驱动的上下文装配

ContextAssembler 支持 Schema 化组装。不同的 Mode（chat/tool/react/rag）使用不同的 Slot 组合：

- chat：Profile + TaskMem + Constraints
- tool：Profile + ToolState + Constraints  
- react：Profile + Tools + Recall + TaskMem + Constraints
- rag：Profile + Recall + Constraints

## 工程实践

- System Prompt 中嵌入的相关文档不宜超过 5-8 段
- 每段开头标注来源（文档名、章节标题）
- 在 Prompt 底部重复约束，防止长上下文"遗忘"规则
- 对于拒绝回答的边界情况（涉政、涉密）提前声明
