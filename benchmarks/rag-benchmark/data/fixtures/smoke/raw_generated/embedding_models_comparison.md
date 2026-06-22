# 嵌入模型对比：BGE、M3E 与 Doubao

嵌入模型（Embedding Model）将文本映射为高维向量，是 RAG 系统的基石。选择嵌入模型直接影响语义检索质量。

## BGE-large-zh-v1.5

BAAI（北京智源人工智能研究院）开发的中文嵌入模型。1024 维，在 MTEB 中文基准上表现优异。支持通过 instruction 参数区分查询和文档的嵌入方式。

- 优点：中文语义理解准确、社区成熟
- 缺点：模型 1.3GB，需要本地 GPU 推理
- 使用方式：通过 HuggingFace Transformers 加载

## M3E-large

Moka 开发的同类模型，同样是 1024 维。在中文相似度任务上表现接近 BGE。

- 优点：轻量级、推理速度快
- 适用场景：对延迟敏感的生产环境

## Doubao-Embedding-Large

火山引擎 Doubao 系列，2048 维，通过 API 调用。适合不想部署本地模型的场景。

- 优点：免部署、维度高、理论上容量更大
- 缺点：API 调用有延迟和成本，已标记为下线

## 评估维度

1. 检索召回率（Recall@K）
2. 排序质量（NDCG@10）
3. 推理延迟（P99）
4. 部署成本

AGI-saber-rag-benchmark 项目提供标准评测流水线，支持在相同语料上对比不同模型的检索效果。
