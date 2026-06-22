# 向量数据库选型对比

## Milvus/Zilliz

分布式向量数据库，支持亿级向量。HNSW/IVF_FLAT 索引。支持标量过滤和混合搜索。生产级推荐。

## Qdrant

Rust 实现的高性能向量 DB。过滤性能出色，Golden Retrieval 能力强。单机部署简单。

## Chroma

轻量级嵌入数据库。pip install 即可用。适合原型验证和小型项目，不擅长大规模集群。

## FAISS (本地)

Meta 的向量相似度搜索库。批量构建、精确检索。内存索引，适合评测和单机场景。
