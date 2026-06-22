# RAGAS 评测框架详解

## Faithfulness

衡量答案是否忠实于检索上下文。Agent 拆答案为声明，逐一验证声明可从上下文中推导。分数 = 可验证声明数 / 总声明数。避免 LLM 幻觉。

## Context Recall

检索到的上下文是否覆盖问题需要的信息。对比 ground truth 和检索上下文的语义重叠。这是检索阶段的评测指标。

## Answer Relevancy

答案是否与问题相关。计算答案与问题的余弦相似度、答案是否包含无关信息。生成式 IR 评估的补充。

## Context Precision

排序质量。相关文档是否排在前面。受检索排序影响最大。NDCG 和 Context Precision 高度相关。
