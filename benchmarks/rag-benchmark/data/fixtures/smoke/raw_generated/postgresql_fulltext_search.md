# PostgreSQL 全文搜索与向量搜索对比

PostgreSQL 作为关系型数据库，其内置的全文搜索能力（tsvector/tsquery）在某些场景中可以作为专用搜索引擎的轻量替代。

## 全文搜索（FTS）

PostgreSQL 的 FTS 通过 to_tsvector 将文本转换为可搜索的词位向量，再用 to_tsquery 匹配。支持中文需要额外的分词插件（如 zhparser 或 jieba 的外部集成）。

```sql
SELECT * FROM documents
WHERE to_tsvector('english', content) @@ to_tsquery('english', 'database & indexing');
```

## 向量搜索（pgvector）

pgvector 扩展使得 PostgreSQL 可以存储和检索向量数据，近似于 Milvus 的轻量替代。适用于数据量百万以内、不希望引入额外基础设施的场景。

## RAG 中的使用

AGI-saber 使用 PostgreSQL 存储 Chunk 原文和元数据，使用 Milvus 做向量检索，使用 Elasticsearch 做 BM25 检索引擎。PostgreSQL 不承担向量搜索角色，而是作为"真相源"保存数据。

## 为什么不同时用 PG 做一切？

- Milvus 的 ANN 搜索性能远高于 pgvector
- ES 的 BM25 实现比 PG FTS 更成熟（中文分词、自定评分）
- 分离各存储服务使系统可以独立扩缩
