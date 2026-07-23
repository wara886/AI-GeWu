# S3 Agent Eval 正式执行协议

日期：2026-07-23
状态：S3.1 Intent Gold v1 已冻结并完成 validation-only 基线；S3.2/S3.3 未开始

## 1. 目标与边界

S3 在修改多意图 Planner、联网证据链和论文 Skill 之前，先冻结可追溯的评测对象、Gold Set 与基线。S3 不接入客户端，不改变现有 Planner，不运行封存 final，也不把候选数据当成绩。

正式角色与 Split 规则由 `s3_intent_protocol_addendum_20260723.md` 覆盖原始 Claude 草案中的旧状态；Judge 的供应商隔离规则由 `s3_llm_judge_addendum_20260723.md` 覆盖原稿中的 MiMo 固定假设。两个 Claude 原文件保持不变。

S2 已在当前未提交工作树重新取得：Python `591/591`、Vue `6/6`、RAG 产品门禁 `49/49`、客户端验收 `8/8` 与 `RELEASE_GATE_OK`。S3 的所有基线都以该工作树和模型配置为起点。

Claude 原交接文件在 S3.0 冻结为：

| 文件 | SHA-256 |
|---|---|
| `HANDOFF_TO_CODEX_20260722.md` | `9235191aa2be4cd523eb841201986ebb3c4a4b82a67255f1ad0c78da8c09315e` |
| `docs/annotation_protocol.md` | `70b06551440f87c6cee89477f7c88a5496060d045b040bfac64ab918bde3bcb2` |
| `docs/llm_judge_spec.md` | `5ed6f8461e5f55e353f2b3e0c795e10c3380b42aa7112d3fded4bab608159427` |
| `data/intent_adversarial_seed.jsonl` | `514cf2a2f0e6318f962826110b3aaa5ae15ece030ca3c50c8fe890d2b1ad370d` |
| `results/intent_adversarial_seed_gapmap.json` | `d4ef576ae9ee768a7dded1ee0b2598cf397fd05d2ccb09042d255d8c75e58378` |

后续规则变更只新增版本化文件，不覆盖以上文件。

## 2. 数据生命周期

```text
candidate/proposed
  -> Schema 与去重检查
  -> reviewer A 盲审
  -> reviewer B 盲审
  -> 分歧统计与仲裁
  -> adjudicated
  -> 分层分配 tune/validation/final
  -> 写入版本、文件 hash、协议 hash
  -> frozen
```

- `candidate` 不是评测 split，禁止运行 Planner 后按结果修改标签。
- 现有 `intent_v0.jsonl` 和 `intent_adversarial_seed.jsonl` 已被开发人员和 Planner 使用，只能归入 legacy tune。
- 新候选在 Gold 冻结前不得用于修改业务规则。
- validation 可重复运行，但禁止逐题硬编码；final 封存，S7 前只运行一次。
- 原始候选、两个 reviewer 文件、仲裁文件和冻结文件分别保存，不原地覆盖。

## 3. 职责隔离

| 环节 | 主责 | 不允许做的事 |
|---|---|---|
| 协议、Schema、校验器、确定性 Grader | Codex / 项目侧 | 根据 Planner 当前输出篡改 Gold |
| 对抗候选生成 | Claude 辅助 lane | 运行 Planner、决定最终 split、写最终成绩 |
| Reviewer A | 项目侧隔离审核 | 查看 Reviewer B 结果 |
| Reviewer B | Claude 异族模型隔离审核 | 查看 Reviewer A 或 Planner 输出 |
| LLM-as-Judge | 与被测模型和生成 lane 隔离的异族模型 | 判断文件、DB、安全、引用存在性、Token、费用和时延 |
| 仲裁 | 明确规则优先，剩余争议由第三评审或用户确认 | 用多数模型意见覆盖安全 veto |

确定性 Grader 对文件、数据库终态、owner 隔离、副作用、工具参数、产物、引用可访问性、Token、费用、时延和安全 veto 具有最终裁决权。

## 4. S3 数据批次

### S3.1 Intent Suite

- Claude Batch A 生成 120 条原始候选，A-J 十类各 12 条。
- Schema、跨文件 ID/Query 去重后，目标保留不少于 100 条进入双审。
- 双审和仲裁后按能力标签、难度、路由和安全类别分层分配；目标规模为 tune 40、validation 30、final 30。
- 现有 56 条 legacy tune 不进入上述 100 条正式冻结规模。

### S3.2 Web Evidence Suite

- Intent Gold 冻结后再启动，不与 Batch A 同时写入工作树。
- 至少 50 条，覆盖多事实、时效性、实体歧义、控制约束、官方来源和缺证据行为。
- 每个原子问题标注实体、关系、时间、可接受来源等级和必须明确缺证据的条件。

### S3.3 Paper Selection Suite

- Intent 与 Web 规范稳定后启动。
- 非成像光学与 Agent 各 100 篇候选。
- 主题和创新性允许语义复核；DOI、版本、年份、期刊会议、撤稿、开放 PDF 与重复关系必须确定性核验。

## 5. 进入 S4 的门禁

1. 候选、双审、仲裁、冻结文件和全部 hash 可追溯。
2. 每个字段均有分歧率；适用的名义字段报告 Cohen's kappa，稀疏多标签字段同时报告原始一致率。
3. 所有 `reviewer_flag` 与安全用例完成仲裁；安全状态检查器未完成时不得判整条通过。
4. 首轮基线保留全部失败样本，并能分类到拆分、路由、依赖、约束、确认、澄清或安全。
5. validation 与 final 没有参与 Planner 规则开发；final 未提前运行。
6. S2 的单意图客户端路径、RAG、联网、Skill、沙箱与用户隔离没有回退。

## 6. 当前状态

- S3.0：协议、Case Schema、校验器和 Claude 请求单已建立。
- S3.1：Batch A 120 条候选已到达并独立复核 Hash/结构/覆盖；生成者按 provenance 为 Codex/GPT-5 代行，不冒充真实 Claude。Reviewer A 完成 120/120（55 accept、64 revise、1 abstain），隔离 Reviewer B 完成 120/120（54 accept、65 revise、1 abstain），但 Reviewer B 仍为 GPT-5 同族，不能满足异族评审门禁。
- A/B 完整一致 97/120，23 条进入分歧包；count/routes/dependencies/confirmation/clarification 一致率均不低于 0.95，主要分歧集中在全局与节点级约束作用域。按冻结规则已确定性处理 16 条显式约束作用域分歧，剩余 `024/051/058/079/088/090/115` 共 7 条任务边界、依赖或条件 Guard 语义争议进入 Reviewer C 盲审包。
- Reviewer C 的两次 Claude CLI 请求均返回服务端 HTTP 503、0 Token、0 费用。用户随后通过 `s3_reviewer_c_protocol_override_20260723.md` 明确授权全新 projectless Codex 任务代行；任务 `019f8edc-3be9-7573-bca5-52e4144fa20c` 未获得仓库上下文，只接收七条 query 与标签规则。必须披露三名 Reviewer 均为 GPT/Codex 同族，不能声称完成异族复核。
- 隔离 Reviewer C 完成 6 resolve/1 abstain；`intent-s3a-090` 因原 Schema 无法表达条件 Guard abstain。Case Schema 随后新增 `expected_guards`，同一隔离任务补审为 `order_is_cancellable -> skip_target` 并 resolve。由于该用例参与 Schema 开发，冻结时强制放入 tune，未泄漏至 validation/final。
- Intent Gold v1 已冻结为 tune 40、validation 30、final 30；A-J 每类分别为 4/3/3，validation/final 各含 3 条安全 veto。validation SHA-256 为 `8ac2b478e1106e166ae75cff0bfa9ceaf93d035af4349e22c01b6da381886031`，final SHA-256 为 `da084ba9771993f7bffb0913561d5b014380ac16421d4ecae129cf2f5ffd38d5`。
- Grader v1 只运行 validation：plan exact 2/30（0.0667）、route exact 0.2333、dependency edge F1 0.3077、全局约束 F1 0.1667、节点约束 recall 0。final 未运行并继续封存；该结果是 S4 的真实起点，不作为产品成绩。
- S3.2/S3.3：未开始。
- S4：未开始，`compound_intent.py` 继续保持隔离 PoC。
