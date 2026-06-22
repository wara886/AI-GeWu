# Synthetic Smoke Fixtures

这里保留两类历史合成数据：

- `raw_generated/`：原正式目录中的 117 篇生成文章；
- `chunks.synthetic_full.jsonl` 和 `golden.manual_synthetic.jsonl`：
  基于生成文章得到的旧 Chunk 与 10 条查询；
- `computer.synthetic.jsonl` 和 `golden.synthetic.jsonl`：更早的 Smoke fixtures。

已知限制：

- chunk 内容由少量模板重复生成，并非真实技术文章；
- document 分组是合成的；
- golden query 大量指向语义不相关的 chunk；
- 每条 query 只有一个目标，不能支持可信的分级 NDCG 评测。
- 历史查询中的 `reviewed=true` 只代表当时手工录入，不代表真实语料审核。

这些数据只允许用于 smoke test，不得生成或宣传模型效果结论。
