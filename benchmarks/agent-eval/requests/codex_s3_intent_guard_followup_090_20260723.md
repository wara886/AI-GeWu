# Reviewer C 补审：intent-s3a-090 条件 Guard

你之前对 `intent-s3a-090` 合理地选择了 `abstain`，因为旧 Schema 无法表达条件 Guard。现在评测 Case Schema 新增：

```json
"expected_guards": [
  {
    "source_intent_id": "i1",
    "target_intent_id": "i2",
    "predicate": "简洁、可判定的英文 snake_case 条件名称",
    "on_false": "skip_target | stop_plan | request_clarification"
  }
]
```

规则：

- Guard 的 source -> target 必须同时存在于 `expected_dependencies`。
- `on_false=skip_target` 表示条件不满足时跳过目标节点，但计划其余部分可正常结束。
- 仍然只根据原 query 判断，不读取任何仓库、A/B 审核、Planner、baseline 或 gap-map。

只复核：`查订单 4412 是否还没出库，如果可以取消就取消。`

请返回单个 JSON 对象，不要 Markdown：

```json
{
  "schema_version": 1,
  "case_id": "intent-s3a-090",
  "decision": "resolve 或 abstain",
  "confidence": 0.0,
  "rationale": "理由",
  "expected_guards": []
}
```
