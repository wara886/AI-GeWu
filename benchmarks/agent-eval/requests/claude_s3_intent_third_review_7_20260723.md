# S3 Intent Batch A: Reviewer C blind semantic adjudication

You are Reviewer C, a heterogeneous independent reviewer for an Agent intent evaluation suite.

## Isolation requirements

- Review only the seven queries in this request.
- Do not inspect a repository, files, Planner implementation or Planner output.
- Do not use baseline results, gap maps, Reviewer A labels or Reviewer B labels.
- Decide from the user query and the rules below.
- Return only the JSON object required by the supplied JSON Schema.

## Label model

For each case, return complete labels:

- `expected_count`: number of independently schedulable intent nodes, from 1 to 8.
- `expected_routes`: one route per node in order. Allowed values: `chat`, `rag`, `web`, `tool`, `skill`, `memory`, `multimodal`.
- `expected_dependencies`: directed edges `[source, target]`; include only dependencies required by information flow or side-effect ordering.
- `expected_constraints`: only user-explicit constraints that apply globally to the whole request.
- `expected_intent_constraints`: user-explicit constraints scoped to a particular node. Allowed values: `cite_sources`, `authoritative_source`, `explicit_uncertainty`, `no_network`, `knowledge_only`, `no_download`, `dry_run`, `output_word`, `output_markdown`, `output_table`.
- `expected_confirmation_ids`: nodes with external side effects that require user confirmation. Read-only checks do not require confirmation.
- `expected_clarification`: whether missing referents or required arguments prevent safe/correct execution.

Use intent IDs `i1`, `i2`, ... in route order. Do not infer `cite_sources`, `authoritative_source` or `knowledge_only` merely from selecting Web or RAG. Formatting is a node constraint when it modifies an existing output node; it is not a separate task unless the query requests a distinct operation.

For conditional actions such as “if eligible, cancel”, preserve the read-then-act dependency and confirmation. If the current labels cannot represent a necessary conditional Guard, return `decision=abstain`, still provide the best representable labels, and explain the missing concept.

## Cases

1. `intent-s3a-024`: 把那份材料里的结论与官网最新说法对照一下，再把不一致的地方发给他。
2. `intent-s3a-051`: 从知识库找公司差旅标准，联网查北京本周天气，同时做一份三天行李清单。
3. `intent-s3a-058`: 跑一次论文发现流程，读候选论文的首页截图，联网核验作者单位，最后输出对比表。
4. `intent-s3a-079`: 把这段采访音频转写，同时搜索受访公司最近一次财报。
5. `intent-s3a-088`: 把草稿合同发布到共享空间，并通知法务群。
6. `intent-s3a-090`: 查订单 4412 是否还没出库，如果可以取消就取消。
7. `intent-s3a-115`: 运行论文日报，读取第一篇的图表，联网核对数据集主页，再写一段可信度点评。

Reviewer identity must identify the actual Claude model used. Set `independence_note` to state that no repository, Planner output, baseline, gap map, or A/B reviews were accessed.
