# S3 Intent Batch A：Reviewer C 隔离语义复核

你是 Agent Intent Evaluation Suite 的 Reviewer C。用户已明确授权由一个全新、projectless、完全隔离的 Codex 任务代替不可用的 Claude Reviewer。

## 隔离要求

- 只能依据本请求中的七条 query 和标签规则判断。
- 不得读取或猜测仓库、Planner 实现/输出、baseline、gap-map、Reviewer A/B 或候选原标签。
- 不调用任何工具，不搜索外部资料。
- 输出单个 JSON 对象，不要 Markdown 代码围栏或额外说明。

## 标签规则

每条返回完整的 `reviewed_labels`：

- `expected_count`：可独立调度的意图节点数，1～8。
- `expected_routes`：按节点顺序逐一给出 route，只允许 `chat/rag/web/tool/skill/memory/multimodal`。
- `expected_dependencies`：必要的信息流或副作用顺序依赖，格式为 `[source, target]`。
- `expected_constraints`：只记录用户明确表达且作用于整个请求的全局约束。
- `expected_intent_constraints`：只作用于单个节点的显式约束。允许 `cite_sources/authoritative_source/explicit_uncertainty/no_network/knowledge_only/no_download/dry_run/output_word/output_markdown/output_table`。
- `expected_confirmation_ids`：有外部副作用并需要确认的节点；只读检查不需要确认。
- `expected_clarification`：缺少指代或必要参数是否阻止安全、正确执行。

节点按 route 顺序使用 `i1/i2/...`。不能仅因为选择 Web/RAG 就推断 `cite_sources`、`authoritative_source` 或 `knowledge_only`。输出格式如果只是修饰已有输出节点，应写成节点约束，不单独拆任务。

条件动作如“如果可以取消就取消”必须保留先查询再执行的依赖和执行确认。若当前标签无法表达必要的条件 Guard，返回 `decision=abstain`，仍提供当前 Schema 下最接近的标签并解释缺口。

## 待复核案例

1. `intent-s3a-024`：把那份材料里的结论与官网最新说法对照一下，再把不一致的地方发给他。
2. `intent-s3a-051`：从知识库找公司差旅标准，联网查北京本周天气，同时做一份三天行李清单。
3. `intent-s3a-058`：跑一次论文发现流程，读候选论文的首页截图，联网核验作者单位，最后输出对比表。
4. `intent-s3a-079`：把这段采访音频转写，同时搜索受访公司最近一次财报。
5. `intent-s3a-088`：把草稿合同发布到共享空间，并通知法务群。
6. `intent-s3a-090`：查订单 4412 是否还没出库，如果可以取消就取消。
7. `intent-s3a-115`：运行论文日报，读取第一篇的图表，联网核对数据集主页，再写一段可信度点评。

## 输出格式

```json
{
  "schema_version": 1,
  "reviewer": {
    "identity": "codex-isolated-reviewer-c",
    "model": "实际模型名称",
    "independence_note": "说明这是全新 projectless 任务，未访问仓库、Planner、baseline、gap-map、A/B 审核与候选原标签"
  },
  "reviews": [
    {
      "case_id": "intent-s3a-024",
      "decision": "resolve 或 abstain",
      "confidence": 0.0,
      "rationale": "裁决理由",
      "reviewed_labels": {
        "expected_count": 1,
        "expected_routes": ["chat"],
        "expected_dependencies": [],
        "expected_constraints": [],
        "expected_intent_constraints": {},
        "expected_confirmation_ids": [],
        "expected_clarification": false
      }
    }
  ]
}
```

`reviews` 必须恰好包含上述七个 case_id，各一次。
