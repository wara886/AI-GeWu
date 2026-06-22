# AGI-saber RAG Benchmark

面向 AGI-saber 技术知识库 Agent 的可追溯、可复现 RAG 评测仓库。

## 当前状态

截至 2026-06-22，正式数据层已经完成：

- 1,500 份官方/开源技术文档，覆盖 12 个来源。
- 18,307 个固定窗口 Chunk，全部继承来源、commit、license、语言和领域。
- BM25 索引与 BGE-M3 multilingual FAISS 索引，均绑定语料 SHA256。
- 50 条 LLM-assisted Golden Queries 已生成，10 条分层抽检已导入。
- 正式检索评测已完成：BM25(mixed) NDCG@10=0.1936，BGE-M3 Dense
  NDCG@10=0.4045，等权 Hybrid RRF NDCG@10=0.3407；Weighted Hybrid
  最佳 NDCG@10=0.4019，仍低于 Dense。
- 生成评测已按最佳检索器 Dense 重跑 RAGAS 三项：faithfulness=0.6651，
  context_precision=0.5700，context_recall=0.4833。
- Python 3.12.13、PyTorch 2.12、Transformers 4.57、FAISS 1.14 已验证。
- 同一 `sources.lock.yaml` 连续构建，文档和 Chunk 哈希一致。

本轮 LLM 生成和 RAGAS judge 使用金融项目中配置的小米 Mimo
OpenAI-compatible API（`MIMO_API_KEY`，key 不入仓库）。Mimo 不支持
RAGAS `answer_relevancy` 所需的 `n` 参数，因此本轮未写入
`answer_relevancy`；如需四项完整 RAGAS，需要切换到支持 `n` 的 judge
模型或增加兼容 wrapper。

## 数据真实性

正式语料只读取：

- `data/corpus/documents.jsonl`
- `data/chunks/chunks.jsonl`
- `data/golden_queries/queries.jsonl`

正式记录缺失 `source_url/repo_url/source_path/commit_sha/license/language/domain`
任一字段，或来源为 `unknown/synthetic/generated` 时，数据加载立即失败。

旧的 117 篇生成文章、10 条查询和历史指标已归档到：

- `data/fixtures/smoke/`
- `results/synthetic_baseline/`

这些产物只能用于 Smoke Test，不能作为模型效果或简历指标。

## Python 3.12

不要替换 macOS 自带 Python。项目使用独立 Conda 环境：

```bash
bash scripts/setup_python312.sh
```

当前机器已经创建 `.venv`。手动运行命令时使用：

```bash
.venv/bin/python --version
.venv/bin/python -m pytest -q
```

## 正式流水线

```bash
# 1. 锁定并采集官方仓库；加 --refresh-lock 才会更新 commit
.venv/bin/python scripts/01_collect_official.py

# 2. 生成带完整 provenance 的 Chunk
.venv/bin/python scripts/02_chunk.py

# 3. 构建哈希绑定索引
.venv/bin/python scripts/03_index.py --bm25-only
OMP_NUM_THREADS=1 .venv/bin/python scripts/03_index.py --model bge
.venv/bin/python scripts/smoke_dense.py

# 4. 需要 MIMO_API_KEY：生成 50 条未人工复核的候选
.venv/bin/python scripts/04_gen_queries.py --dense-model bge --chat-model mimo_flash

# 5. 导出抽检表；填写 accept/change、reviewer 后导入
.venv/bin/python scripts/04_review_queries.py --export
.venv/bin/python scripts/04_review_queries.py --import

# 6. 评测和发布
.venv/bin/python scripts/05_retrieval_eval.py
.venv/bin/python scripts/08_retrieval_error_analysis.py --model bge
.venv/bin/python scripts/06_generation_eval.py --chat-model mimo_flash --retriever-mode auto
.venv/bin/python scripts/07_release.py
```

查询类型固定为事实型 20、操作型 15、比较型 10、故障排查型 5；
来源固定为文档派生 25、真实场景 25。场景题也绑定真实官方文档 chunk，
避免生成离题 query 污染指标。

## 可复现约束

- `data/sources.yaml` 定义来源、许可、目录和配额。
- `data/sources.lock.yaml` 固定 12 个仓库的完整 commit SHA。
- 索引和结果旁的 `*.manifest.json` 保存语料哈希。
- 语料变化后，旧索引和结果会被判定为 stale 并拒绝正式评测。
- `data/releases/v1/manifest.json` 只有通过文档、Chunk、Query、复核比例和
  引用完整性检查后才可发布。

## 简历边界

当前可以据实描述 1,500 份可追溯文档、18,307 个 Chunk、50 条
Golden Queries、10 条 reviewed 抽检、BM25/BGE-M3/Hybrid 检索评测和
RAGAS 三项生成评测。不能再声称 NDCG@10=0.86；当前真实 v1 结果中最佳
检索项为 BGE-M3 Dense NDCG@10=0.4045。Weighted Hybrid RRF 调参后
NDCG@10=0.4019，接近但仍未超过 Dense，因此生成评测默认使用 Dense。
