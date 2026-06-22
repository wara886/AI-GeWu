# AI Agent 四层记忆系统设计

AI Agent 的记忆系统是区别于单轮问答的关键能力。AGI-saber 实现了四层记忆架构，使 Agent 能记住和利用历史信息。

## 第一层：短期记忆（Short-Term Memory）

基于滑动窗口，保留最近 N 轮对话的最原始消息。超出窗口的消息被丢弃。用于维持当前对话的上下文连贯性。

## 第二层：长期记忆（Long-Term Memory）

基于向量嵌入的语义记忆。当重要信息需要长久保存时，计算嵌入并存储到 PostgreSQL。启动时批量加载到内存，通过余弦相似度召回。

长期记忆还包括 consolidate 机制：定期进行去重、重要性衰减和 TTL 淘汰，防止记忆库无限膨胀。

## 第三层：用户偏好（Preference）

持久化的用户配置和偏好设置。以 KV 形式存储，Agent 启动时从 PostgreSQL 加载。偏好影响 Agent 的行为模式（如语言风格、回复长度偏好）。

## 第四层：图谱记忆（GraphMemory）

建立在 Neo4j 图数据库上的增强记忆层。长期记忆的每次写入和 consolidate 都会自动同步到 Neo4j 图中，节点间建立 SIMILAR_TO 关系边。

图谱记忆支持**图扩展召回**：向量召回 top-k 后，在图中做一跳或多跳扩展，召回更多语义相关的记忆。

## 初始化顺序

Agent 启动时，四层记忆的初始化顺序为：KG（图谱客户端）→ 图记忆 → 长时记忆加载（触发 bulk_index）→ ContextAssembler 装配。
