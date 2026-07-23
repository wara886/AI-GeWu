# 交接给 Codex（S0/S2 相关，现在即可处理）

来源：Agent Eval 数据准备 track（① 生成 / ② 审核 / ③ Judge）。
本文件只含**与 S0–S2 有交集**的事项；评测集内容不在 S0–S2 消费，Codex 无需现在读。

---

## 1. [S2 / ENV-01] 评分器伪隔离 + 缺依赖（真 Bug，现在修）

`benchmarks/agent-eval/scripts/eval_intent_plan.py` 自称离线，但：

```
from internal.agent.compound_intent import plan_intents
```

会触发 `apps/python-agent/internal/agent/__init__.py` 的全量导入链
`agent → internal.skills → paper_daily → pypdf`，
当前干净环境缺 `pypdf`，直接 `ModuleNotFoundError: No module named 'pypdf'`。

**要做（并入 S2）：**
- 依赖锁补 `pypdf`（或确认 `paper_daily` 的重依赖为可选、惰性导入）；**或**
- 给评分器一条不经包 `__init__` 的导入路径（按文件直接加载 `compound_intent`，它只依赖 `re`/`dataclasses`/`typing`，自洽）。
- 验收：干净环境能跑通 `eval_intent_plan.py`，不再拉起 skills/pypdf。

（我本地是用 `importlib` 按文件加载 `compound_intent` 绕过 `__init__` 才跑通的，**未改动环境**。）

## 2. [S0 冻结清单] 新增文件登记为 experimental / not-integrated

我在 `benchmarks/agent-eval/` 下新增 4 个文件，请在 S0 工作树盘点中登记，**保留为 tune 候选，不接客户端、不作为成绩**，与既有 `intent_v0.jsonl` / `compound_intent.py` 同属"隔离 PoC，S0 决定去留"：

| 文件 | 性质 |
|---|---|
| `docs/annotation_protocol.md` | 标注协议（词表/规则/仲裁） |
| `docs/llm_judge_spec.md` | LLM-as-Judge 规格（设计稿，非运行） |
| `data/intent_adversarial_seed.jsonl` | 30 条对抗 seed，全部 `split:"tune"` |
| `results/intent_adversarial_seed_gapmap.json` | gold vs planner 分歧图 |

这些**不是**要接入的实现，S0 只需归类冻结，不混入提交面。

## 3. [FYI，不阻塞 S0–S2] 泛化缺口基线（归 S4）

对抗 seed 暴露当前确定性 planner 的泛化缺口：**同源 26/26=1.00 → 对抗 9/30=0.30**，
确认门(0/4，安全相关)、控制约束(0/4)、三意图/混合路由(0/3)全线击穿。
→ S4 改多意图规划器时以此为基线，**别逐个加实体规则**。S0–S2 无需处理此项。

---

**回给我什么：** S2 完成后告诉我"干净环境已绿 + 评分器可跑"，我再交第二批（经双审冻结的 validation/final + gap-map 基线）。
