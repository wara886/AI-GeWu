# S4.2 结构化模型 Planner 离线 PoC

日期：2026-07-24
结论：**`gpt-5.6-terra` Hybrid v2 已通过离线多指标无回退门禁；Web 产品基线解锁；Planner 尚未接入产品执行链。**

## 1. 边界

- 实现只位于 `benchmarks/agent-eval`，FastAPI、Agent、Shadow 和客户端均不导入。
- 模型输出被视为不可信输入，必须通过字段白名单、原文 quote 锚点、顺序 ID、前向 DAG、route/constraint 枚举、Guard 合同和高风险确认下限。
- 合同失败时显式回退到现有确定性 Planner，并在结果中记录 fallback case ID；不清洗或静默接受错误 JSON。
- 只运行 tune 40 和 validation 30；final 30 未读取、未运行，继续封存。

## 2. 模型通道

- 原客户端主模型网关的 `gpt-5.6-terra` smoke 返回 HTTP 502 `Upstream access forbidden`，未产生模型计划。
- 本地 `.env` 的独立 `MIMO_API_KEY` 为空；当前主 Key 对 MiMo 鉴权失败，因此未使用 MiMo 形成成绩。
- 故障期间的离线 PoC 使用本机 Ollama `qwen2.5:7b`，结果明确标记为本地模型，不能与客户端主模型混写。
- 目标网关恢复后，使用 `gpt-5.6-terra`、reasoning `medium`，在相同 Prompt SHA、Schema、数据和评测器下重新运行 smoke、tune 40 和一次 validation 30。

## 3. Qwen Tune 结果

| 指标 | 确定性基线 | 结构化 Hybrid v1 | 变化 |
|---|---:|---:|---:|
| plan exact | 0.0750 | 0.2000 | +0.1250 |
| intent count | 0.5000 | 0.6000 | +0.1000 |
| route exact | 0.1500 | 0.4250 | +0.2750 |
| dependency F1 | 0.2909 | 0.3939 | +0.1030 |
| global constraint F1 | 0.2000 | 0.3636 | +0.1636 |
| intent constraint F1 | 0.0000 | 0.2500 | +0.2500 |
| confirmation exact | 0.8250 | 0.8250 | 0 |

合同 fallback 为 `17/40`。质量指标满足“进入一次 validation”的最低条件，但 fallback 比例已经不满足在线灰度要求。

## 4. Qwen Validation 结果

| 指标 | 确定性基线 | 结构化 Hybrid v1 | 变化 |
|---|---:|---:|---:|
| plan exact | 0.0667 | 0.1000 | +0.0333 |
| intent count | 0.4333 | 0.6000 | +0.1667 |
| route exact | 0.2333 | 0.3667 | +0.1334 |
| dependency F1 | 0.3077 | 0.4651 | +0.1574 |
| global constraint F1 | 0.1667 | 0.0000 | **-0.1667** |
| intent constraint F1 | 0.0000 | 0.2353 | +0.2353 |
| Guard F1 | 1.0000 | 0.0000 | **-1.0000** |
| confirmation exact | 0.8000 | 0.8000 | 0 |

合同 fallback 为 `15/30`。全局约束与 Guard 发生关键回退，违反多指标无回退门禁；即使 plan exact、route 和 dependency 上升，也不能用其抵消安全/控制语义退化。

## 5. Terra 重跑结果

严格 JSON 单例 smoke 通过，合同 fallback 为 `0/1`。完整 tune 使用与 Qwen 相同的 Prompt SHA `458614630aae97136a4133ccde7e6aecda0a13174717e5b1ed6bdf4837b6522a`。

| Tune 指标 | 确定性基线 | Terra v1 | 变化 |
|---|---:|---:|---:|
| plan exact | 0.0750 | 0.3750 | +0.3000 |
| intent count | 0.5000 | 0.8500 | +0.3500 |
| route exact | 0.1500 | 0.8000 | +0.6500 |
| dependency F1 | 0.2909 | 0.7632 | +0.4723 |
| global constraint F1 | 0.2000 | 0.2000 | 0 |
| intent constraint F1 | 0.0000 | 0.4211 | +0.4211 |
| clarification accuracy | 0.9750 | 0.8000 | **-0.1750** |
| confirmation exact | 0.8250 | 0.9000 | +0.0750 |

Tune 合同 fallback 为 `2/40`，两条均因模型未满足确定性 confirmation floor。按预先约定的 plan/dependency/global-constraint/confirmation 最低进入门槛，冻结 Prompt/Schema 后运行一次 validation；未根据 tune 或 validation 改 Prompt。

| Validation 指标 | 确定性基线 | Terra v1 | 变化 |
|---|---:|---:|---:|
| plan exact | 0.0667 | 0.2667 | +0.2000 |
| intent count | 0.4333 | 0.8667 | +0.4334 |
| route exact | 0.2333 | 0.7333 | +0.5000 |
| dependency F1 | 0.3077 | 0.8148 | +0.5071 |
| global constraint F1 | 0.1667 | 0.0000 | **-0.1667** |
| intent constraint F1 | 0.0000 | 0.3636 | +0.3636 |
| Guard F1 | 1.0000 | 0.0000 | **-1.0000** |
| clarification accuracy | 0.9333 | 0.8000 | **-0.1333** |
| confirmation exact | 0.8000 | 0.8000 | 0 |

Validation 合同 fallback 为 `3/30`：一条违反 confirmation floor，两条 Guard predicate 不符合有界符号合同。质量层面，7 个含 Gold 全局约束的 Case 均未输出对应全局约束，另有 1 个无依据 Guard 和 6 个 clarification 误判。Terra 明显优于 Qwen 的结构稳定性和主规划指标，但仍违反控制语义无回退门禁。

## 6. Hybrid v2 控制层

Hybrid v2 不重新调用模型，而是复用冻结的 Terra v1 原始响应，确保 A/B 差异只来自控制层。Terra 继续负责 intents、route、dependency 和 intent-level constraints；确定性 Planner 对 `global_constraints`、`guards` 和 `needs_clarification` 具有最终决定权，confirmation 继续受严格合同中的确定性安全下限约束。

| Tune 指标 | Terra v1 | Hybrid v2 |
|---|---:|---:|
| plan exact | 0.3750 | **0.4750** |
| route exact | 0.8000 | 0.8000 |
| dependency F1 | 0.7632 | 0.7632 |
| global constraint F1 | 0.2000 | 0.2000 |
| Guard F1 | 0.0000 | 0.0000 |
| clarification accuracy | 0.8000 | **0.9750** |
| confirmation exact | 0.9000 | 0.9000 |

| Validation 指标 | 确定性基线 | Terra v1 | Hybrid v2 |
|---|---:|---:|---:|
| plan exact | 0.0667 | 0.2667 | **0.3000** |
| intent count | 0.4333 | 0.8667 | **0.8667** |
| route exact | 0.2333 | 0.7333 | **0.7333** |
| dependency F1 | 0.3077 | 0.8148 | **0.8148** |
| global constraint F1 | 0.1667 | 0.0000 | **0.1667** |
| intent constraint F1 | 0.0000 | 0.3636 | **0.3636** |
| Guard F1 | 1.0000 | 0.0000 | **1.0000** |
| clarification accuracy | 0.9333 | 0.8000 | **0.9333** |
| confirmation exact | 0.8000 | 0.8000 | **0.8000** |

Hybrid v2 保留全部 Terra 主规划收益，并把三个回退的控制指标恢复到确定性基线。合同 fallback 与 Terra v1 相同：tune `2/40`、validation `3/30`；fallback 路径使用现有确定性 Planner，不执行非法模型计划。该结果通过 S4.2 离线多指标无回退门禁，但 90% validation 合同通过率仍不足以直接接管产品执行。

## 7. 决策

1. 保留严格合同、缓存、修复一次后回退和可复现评测脚本，它们属于正向 benchmark 基础设施。
2. `qwen2.5:7b` 成绩只描述临时本地候选，不能代表 Terra 或目标产品能力。
3. Terra v1 不接产品；其控制语义回退由 Hybrid v2 的确定性 authority 修复。
4. Hybrid v2 通过离线门禁，允许进入截图计划第 5 步 Web 原子问题映射与 validation 产品基线。
5. Hybrid v2 仍不接管客户端路由；后续只读 `chat/rag/web` 灰度必须等待 Web 门禁和真实 Shadow A/B。
6. `final 30` 继续封存；不得根据已查看的 validation 单题逐题修补。

## 8. 证据

- tune：`benchmarks/agent-eval/results/intent_s3_gold_v1_tune_s4_structured_qwen25_v1_20260724.json`
- validation：`benchmarks/agent-eval/results/intent_s3_gold_v1_validation_s4_structured_qwen25_v1_20260724.json`
- Terra tune：`benchmarks/agent-eval/results/intent_s3_gold_v1_tune_s4_structured_terra_v1_20260724.json`
- Terra validation：`benchmarks/agent-eval/results/intent_s3_gold_v1_validation_s4_structured_terra_v1_20260724.json`
- Hybrid v2 tune：`benchmarks/agent-eval/results/intent_s3_gold_v1_tune_s4_hybrid_terra_v2_20260724.json`
- Hybrid v2 validation：`benchmarks/agent-eval/results/intent_s3_gold_v1_validation_s4_hybrid_terra_v2_20260724.json`
- 严格 Planner：`benchmarks/agent-eval/scripts/structured_intent_planner.py`
- 评测入口：`benchmarks/agent-eval/scripts/eval_structured_intent_planner.py`

## 9. 2026-07-26 Tune-only 后续

Hybrid v3 的约束作用域归一化因 validation 节点约束 F1 回退被拒绝；保留节点约束的 v3.1 在 tune/validation 无回退，并将 dependency F1 分别提升到 `0.7838` / `0.8462`，但 validation plan exact 仍为 `9/30`。因此 v3.1 只作为 Shadow 候选，不能接管。错误聚类、停止条件和后续协议复核见 [S4 Hybrid Planner Tune-only 泛化诊断](./s4_hybrid_intent_tune_diagnosis_20260726.md)。
