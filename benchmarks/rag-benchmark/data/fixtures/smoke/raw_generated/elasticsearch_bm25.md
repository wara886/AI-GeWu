# Elasticsearch BM25 排名原理

Elasticsearch（ES）是基于 Lucene 的分布式搜索引擎，BM25（Best Matching 25）是其默认的相似度评分算法。BM25 是 TF-IDF 的改进版本。

## BM25 公式

BM25 的核心公式考虑三个因素：词频（TF）、逆文档频率（IDF）和字段长度归一化。

score(D, Q) = Σ IDF(qi) × TF(qi, D) × (k1 + 1) / (TF(qi, D) + k1 × (1 - b + b × |D| / avgdl))

- k1 控制词频饱和速度（默认 1.2）
- b 控制文档长度归一化强度（默认 0.75）

## 在 RAG 中的角色

ES 是 AGI-saber 三路混合检索中的关键词检索路。相比 Milvus 的语义检索，ES/BM25 在专有名词、代码片段、版本号等精确匹配场景下有天然优势。

## 中文分词

ES 对中文需要使用 ik_smart 或 ik_max_word 等分词插件。分词质量直接影响 BM25 效果。jieba 分词在离线评测中也常与 ES 配合使用。

## RRF 融合中的作用

在 RRF 融合中，ES 的排名与 Milvus 的排名通过倒数秩求和。ES 排得高的文档即使在 Milvus 中得分低，也可能因为 RRF 的加成进入最终 top-k。

## 部署建议

- ES 建议内存至少 4GB（堆内存 2GB）
- 中文场景必须安装 analysis-ik 插件
- 映射（mapping）中设置分字段，title 权重高于 body
