# Neo4j 知识图谱在 AI Agent 中的应用

知识图谱是一种用图结构表示实体及其关系的技术，在 AI 系统中扮演着越来越重要的角色。Neo4j 是最流行的图数据库之一，其 Cypher 查询语言为图遍历和分析提供了强大支持。

## 为什么 Agent 需要知识图谱

LLM 的上下文窗口有限、存在幻觉，且难以处理多跳推理。知识图谱提供结构化的事实记忆，使得 Agent 可以：

1. **精确召回**：图谱中的关系可以精确回答"谁"、"什么"、"和什么关系"这类问题
2. **多跳推理**：通过图遍历，Agent 可以从 A 关联到 B，再到 C
3. **记忆增强**：长期记忆可表示为实体-关系图，启动时批量索引到图中

## GraphMemory 架构

GraphMemory 是连接 LongTerm 记忆与 Neo4j 的桥梁。每当有新长期记忆写入时，自动调用 add_to_graph 将该记忆节点加入图谱，并与最近 N 条记忆建立相似边。

```python
def add_to_graph(self, item, neighbors=None):
    # 创建或合并记忆节点
    node_id = f"memory:{item.id}"
    query = """
    MERGE (m:Memory {id: $node_id})
    SET m.content = $content, m.importance = $importance
    """
    self.exec(query, node_id=node_id, content=item.content, importance=item.importance)
    # 与邻居建立相似边
    if neighbors:
        for n in neighbors:
            nid = f"memory:{n.id}"
            self.exec("MATCH (a:Memory {id: $a}), (b:Memory {id: $b}) MERGE (a)-[:SIMILAR_TO]->(b)",
                      a=node_id, b=nid)
```

## 实体抽取

KGStore 使用 LLM 从 Chunk 内容中抽取实体和关系。抽取结果写入 Neo4j，使 RAG 的检索增加一路图查询。
