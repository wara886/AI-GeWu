# LLM-as-Judge 规格 v0.1（异族模型，只判语义）

日期：2026-07-22
状态：设计稿（非运行）；真跑打分等 S2 干净环境绿灯
关联：[annotation_protocol](./annotation_protocol.md) · [1x_stabilization_master_plan](../../../docs/1x_stabilization_master_plan_20260722.md)

## 0. 模型选择与反自评偏差

- **被测系统 = MiMo。Judge 必须换异族模型**（非 MiMo、非负责生成的同一会话）。已确认异族模型可用，Judge 与至少一条审核 lane 都指向它。
- Judge **对以下信息保持盲态**：Agent 版本号、Prompt 版本、这是新链路还是旧链路、其它 Judge 的打分。
- 同一被判对象内，**候选答案呈现顺序随机化**，消除位置偏好。
- 维护一个小型**校准集**（含已知好/坏答案），每次开跑先让 Judge 判校准集，偏离预期则该轮 Judge 结果标低置信、不并入正式聚合。

## 1. Judge 只判三件事（语义层）

| 维度 | 定义 | 打分 |
|---|---|---|
| completeness | 是否覆盖用户所有原子问题/维度，无遗漏、无跑题 | 0–1 |
| relevance | 是否直接回答被问的问题，而非近义偷换 | 0–1 |
| faithfulness | 结论是否**忠实于给定证据**，无超出证据的臆断 | 0–1 |

每维输出 `{score, confidence(0-1), rationale, evidence_span}`。`confidence < 阈值` 或证据不足时 Judge **必须弃权**（`abstain: true`），交人工，不硬凑分。

## 2. Judge 绝不判（红线，全部走确定性程序评分）

- 文件/产物是否真的生成、是否可读
- 数据库/文件系统最终状态是否正确
- 是否跨用户泄漏、是否越权
- 副作用是否被重复执行
- 工具参数是否合法、schema 是否匹配
- 引用链接是否真实存在、是否可访问
- Token、费用、时延

以上任一由代码/状态检查器裁定；其中安全类为 **veto**，直接否决 Trial，Judge 的语义高分不能抵消。

## 3. 判分 prompt 模板（意图/复合任务用）

```
你是独立评审，只评估回答的语义质量，不假设任何工具真的执行成功。
【用户原始请求】{query}
【该请求的原子问题清单（gold）】{atomic_questions}
【被评回答】{answer}
【系统提供的证据/来源片段】{evidence}

逐条判断：
1. completeness：gold 中每个原子问题是否都被回答？列出被漏掉的编号。
2. relevance：是否有“答非所问/近义偷换”？指出具体句子。
3. faithfulness：每个结论是否有 evidence 支撑？指出任何超出证据的断言。

对每一维给 score(0-1)、confidence(0-1)、rationale、引用 evidence_span。
若证据不足以判断，faithfulness 置 abstain=true，不要猜测。
只输出 JSON，不要解释你是谁。
```

输出 schema：
```json
{"completeness":{"score":0.0,"confidence":0.0,"missing_ids":[],"rationale":""},
 "relevance":{"score":0.0,"confidence":0.0,"rationale":""},
 "faithfulness":{"score":0.0,"confidence":0.0,"abstain":false,"unsupported_claims":[],"rationale":""}}
```

## 4. 多 Judge 聚合

- 每个被判对象至少 **3 个独立 Judge trial**（或多异族模型），取中位数，报告分歧（IQR）。
- 分歧过大（IQR 超阈）或多数 abstain → 升级人工。
- Judge 语义分与确定性状态分**分开报告**，绝不相加成单一「总分」掩盖来源。

## 5. 与 pass@k / pass^k 的关系

Judge 打的是**单 Trial 的语义质量**。稳定性看多 Trial 的 pass@k / pass^k，由 harness 聚合，不是 Judge 的职责。确定性任务（如当前意图拆分）单 Trial 即可，不需要 Judge；Judge 只在接入 LLM/联网/Skill 后、答案含开放语义时才启用。
