# AGI-saber RAG Benchmark

面向 AGI-saber 技术知识库 Agent 的可追溯、可复现 RAG 评测仓库。

## 当前状态

截至 2026-07-06，正式数据层已经完成：

- 1,500 份官方/开源技术文档，覆盖 12 个来源。
- 18,307 个固定窗口 Chunk，全部继承来源、commit、license、语言和领域。
- BM25 索引与 BGE-M3 multilingual FAISS 索引，均绑定语料 SHA256。
- 50 条 LLM-assisted Golden Queries 已生成，10 条分层抽检已导入。
- Golden Queries v2 已生成 150 条 query，49 条 Codex-assisted review rows
  已导入；多相关 chunk 标签和独立 `results/v2/` 输出已跑完。
- 正式检索评测已完成：BM25(mixed) NDCG@10=0.1936，BGE-M3 Dense
  NDCG@10=0.4045，等权 Hybrid RRF NDCG@10=0.3407；Weighted Hybrid
  最佳 NDCG@10=0.4019，仍低于 Dense。
- 生成评测已按最佳检索器 Dense 重跑 RAGAS 三项：faithfulness=0.6651，
  context_precision=0.5700，context_recall=0.4833。
- v2 检索评测已完成：BM25(mixed) NDCG@10=0.1964，BGE-M3 Dense
  NDCG@10=0.4295，等权 Hybrid RRF NDCG@10=0.3903；Weighted Hybrid
  最佳 NDCG@10=0.4338，参数为 dense_weight=1.0、bm25_weight=0.3、
  rrf_k=20、fetch_multiplier=5。
- v2 生成评测使用 Weighted Hybrid RRF 重跑 RAGAS 三项：faithfulness=0.6439，
  context_precision=0.5172，context_recall=0.3684。
- v2.5 retrieval-only rerank fusion 是当前最佳严格检索实验：
  NDCG@10=0.6420，Recall@10=0.5678，Hit@10=0.9400。
- v2.4 deterministic variants/routes 已做 no-rerank 诊断：plain weighted
  hybrid NDCG@10=0.4383，而 variants/routes 路径降到 0.2665，因此 routes
  不应作为默认检索策略。
- v2.5 确认排序策略是主要瓶颈之一：在 doc-window 候选池上使用
  `z(reranker_score) + 0.4 * z(candidate_score)`，将严格 retrieval-only
  NDCG@10 从 0.6163 提升到 0.6420。
- Python 3.12.13、PyTorch 2.12、Transformers 4.57、FAISS 1.14 已验证。
- 同一 `sources.lock.yaml` 连续构建，文档和 Chunk 哈希一致。

本轮 LLM 生成和 RAGAS judge 使用金融项目中配置的小米 Mimo
OpenAI-compatible API（`MIMO_API_KEY`，key 不入仓库）。Mimo 不支持
RAGAS `answer_relevancy` 所需的 `n` 参数，因此本轮未写入
`answer_relevancy`；如需四项完整 RAGAS，需要切换到支持 `n` 的 judge
模型或增加兼容 wrapper。

## Token 保护

默认检索实验不需要外部 LLM：BM25、BGE-M3 FAISS、BGE reranker、rerank
score cache、error analysis 都是本地执行，不消耗 Mimo token。

会消耗 Mimo token 的入口只有 Golden Query 生成、query rewrite cache miss、RAG
答案生成和 RAGAS judge。日常开发优先使用下面的省 token 跑法：

```bash
# 只跑检索和本地 rerank；rewrite 即使开启也只读 cache，不补调用
.venv/bin/python scripts/05_retrieval_eval.py \
  --benchmark-version v2 \
  --enable-query-rewrite \
  --query-rewrite-cache-readonly \
  --reranker bge-reranker-v2-m3 \
  --rerank-score-cache data/rerank_cache/v2/bge_reranker_v2_m3.jsonl \
  --rerank-cache-readonly

# 小样本生成 smoke test：最多 10 条，只生成 raw，不跑 RAGAS judge
.venv/bin/python scripts/06_generation_eval.py \
  --benchmark-version v2 \
  --generation-limit 10 \
  --skip-ragas

# 已有 raw 输出时，只抽样 20 条跑 RAGAS；结果会标记 sampled/provisional
.venv/bin/python scripts/06_generation_eval.py \
  --benchmark-version v2 \
  --ragas-only \
  --raw-input results/v2/generation_raw.json \
  --ragas-sample-size 20
```

`scripts/run_all.sh` 默认跳过生成/RAGAS，避免误触发外部 API。需要显式设置
`RUN_GENERATION_EVAL=1` 才会跑生成；需要正式 RAGAS 再额外设置
`RUN_RAGAS=1`。

## 数据真实性

正式 v1 语料只读取：

- `data/corpus/documents.jsonl`
- `data/chunks/chunks.jsonl`
- `data/golden_queries/queries.jsonl`

正式 v2 query 路径为：

- `data/golden_queries/v2/queries.jsonl`
- `results/v2/`
- `data/releases/v2/manifest.json`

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

# 4a. v1：需要 MIMO_API_KEY，生成 50 条未人工复核的候选
.venv/bin/python scripts/04_gen_queries.py --dense-model bge --chat-model mimo_flash

# 4b. v2：生成 150 条候选，默认 BM25/Dense 各取 30，并加入同文档相邻 chunk
.venv/bin/python scripts/04_gen_queries.py \
  --benchmark-version v2 \
  --dense-model bge \
  --chat-model mimo_flash \
  --judge-batch-size 50 \
  --judge-max-tokens 4000

# 5a. v1：导出抽检表；填写 accept/change、reviewer 后导入
.venv/bin/python scripts/04_review_queries.py --export
.venv/bin/python scripts/04_review_queries.py --import

# 5b. v2：至少人工复核 30 条后导入
.venv/bin/python scripts/04_review_queries.py --benchmark-version v2 --export
.venv/bin/python scripts/04_review_queries.py --benchmark-version v2 --import

# 6a. v1：评测和发布
.venv/bin/python scripts/05_retrieval_eval.py
.venv/bin/python scripts/08_retrieval_error_analysis.py --model bge
.venv/bin/python scripts/06_generation_eval.py --chat-model mimo_flash --retriever-mode auto
.venv/bin/python scripts/07_release.py

# 6b. v2：独立输出到 results/v2，不覆盖 v1
.venv/bin/python scripts/05_retrieval_eval.py --benchmark-version v2
.venv/bin/python scripts/08_retrieval_error_analysis.py --benchmark-version v2 --model bge
.venv/bin/python scripts/06_generation_eval.py \
  --benchmark-version v2 \
  --chat-model mimo_flash \
  --retriever-mode auto \
  --ragas-max-workers 8
.venv/bin/python scripts/07_release.py --benchmark-version v2
```

查询类型固定为事实型 20、操作型 15、比较型 10、故障排查型 5；
来源固定为文档派生 25、真实场景 25。场景题也绑定真实官方文档 chunk，
避免生成离题 query 污染指标。

v2 查询类型固定为事实型 40、操作型 45、比较型 30、故障排查型 35；
来源固定为文档派生 75、真实场景 75。v2 要求平均每题相关 chunk 数至少
2.0，用于降低“检到同文档相邻 chunk 但 exact chunk 未命中”的低估问题。

## 可复现约束

- `data/sources.yaml` 定义来源、许可、目录和配额。
- `data/sources.lock.yaml` 固定 12 个仓库的完整 commit SHA。
- 索引和结果旁的 `*.manifest.json` 保存语料哈希。
- 语料变化后，旧索引和结果会被判定为 stale 并拒绝正式评测。
- `data/releases/v1/manifest.json` 或 `data/releases/v2/manifest.json` 只有通过文档、Chunk、Query、复核比例和
  引用完整性检查后才可发布。

## 简历边界

当前可以据实描述 1,500 份可追溯文档、18,307 个 Chunk、v1 50 条
Golden Queries、v2 150 条 Golden Queries、BM25/BGE-M3/Hybrid 检索评测和
RAGAS 三项生成评测。不能再声称 NDCG@10=0.86 或 0.87；当前真实 v1 结果中
最佳检索项为 BGE-M3 Dense NDCG@10=0.4045，最新 v2 结果中最佳检索项为
Weighted Hybrid RRF NDCG@10=0.4338；当前最佳 retrieval-only 实验为 v2.3
candidate-grid rerank NDCG@10=0.6163，v2.5 rerank fusion NDCG@10=0.6420。
v2.4 routes 诊断是负向结果，不能写成效果提升。v2 review 是
Codex-assisted，一旦用于简历或正式对外材料，建议再补一次人工抽检。
