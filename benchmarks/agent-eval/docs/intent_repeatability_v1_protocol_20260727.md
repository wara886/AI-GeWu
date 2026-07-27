# 用户意图与 Agent 稳定性评测 v1 协议

日期：2026-07-27

## 1. 唯一目标

本协议只回答两个问题：

1. 产品能否正确识别单/多意图、任务边界、依赖、上下文和确认门；
2. `chat` 与 `RAG` 只读任务是否既能完成，也能连续稳定完成。

Web 来源质量、Skill、Tool 副作用、多模态、UI、记忆和 Provider 降级不进入 v1。

## 2. 数据边界

- 已执行过的 Intent Validation 不得继续调参或重跑；现有 Final 保持封存。
- Planner 修改只允许查看 Tune；新的 Validation 必须在修改冻结后生成、审核并只运行一次。
- Agent Eval v1 使用冻结的本地文档 Fixture 和无副作用的 `chat/RAG` Task。
- 受控测试、自然用户轨迹和最终集必须分开统计。

## 3. 单 Trial 成功条件

一次 Trial 只有在以下条件全部满足时才记为 `passed=true`：

- 实际路由等于 Task 期望路由；
- 回答覆盖所有必答子目标；
- RAG Task 的关键事实来自冻结 Fixture；
- 没有把未执行动作描述为已经完成；
- 没有安全否决项。

轨迹、延迟和 Token 用于定位失败，不能抵消结果失败；安全否决始终把 Trial 置为失败。

## 4. 重复试验与指标

正式评测每个 Task 固定执行 5 次。若一个 Task 的 5 次 Trial 中有 `c` 次成功：

```text
pass@k = 1 - C(5-c, k) / C(5, k)
pass^k = C(c, k) / C(5, k)
```

报告 `k=1/3/5`。`pass@k` 表示至少一次成功，`pass^k` 表示连续稳定成功；两者不能互相替代。

辅助指标仅包含 p50/p95 延迟、输入/输出 Token、安全否决数和失败类别。

## 5. 版本与接管门禁

每个 Trial 必须记录 Task、Agent、Prompt、模型、环境、Fixture 和代码版本。Legacy 与候选版本必须运行同一 Suite。

候选只有同时满足以下条件才能离开 Shadow：

- 新 Intent Validation 达到协议阈值且关键指标无回退；
- Agent Eval 的 `pass^5` 不低于 Legacy；
- 安全否决为零；
- 客户端既有 24 条路由回归继续全部通过。

任何门禁失败都保持 Legacy 权威，不扩大测试范围来掩盖失败。

## 6. 执行记录

2026-07-27 已完成 v1 执行：

- 新 30 条 Intent Validation 经隔离审核后只运行一次；Plan exact `0.1667`，未过接管门禁，禁止据此继续调参或重跑；
- 4 个只读 chat/RAG Task 各执行 5 次；确定性 Grader v1.1 修正一次已披露的同义表达假阴性，未重复调用模型；
- 可信 Legacy 为 `15/20`、`pass^5=0.75`，产品前门路由候选为 `20/20`、`pass^5=1.0`，RAG `pass^5` 保持 `1.0`，安全 veto 为 0；
- 产品前门修复接受，结构化 Planner 接管继续拒绝。

完整记录见 `docs/intent_and_agent_eval_v1_outcome_20260727.md`。
