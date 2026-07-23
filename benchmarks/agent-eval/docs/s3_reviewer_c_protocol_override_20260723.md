# S3 Reviewer C 协议例外 v1.0

日期：2026-07-23
状态：用户明确授权，立即生效

## 1. 变更原因

原 S3 协议要求 Reviewer C 使用 Claude 或其他异构模型。Claude CLI 已连续两次返回服务端 HTTP 503 `No available accounts`，两次请求均为 0 Token、0 费用，未产生任何审核结果。

用户于 2026-07-23 明确决定：允许由一个全新创建、与当前任务完全隔离的 Codex 对话代替 Claude，完成剩余 7 条语义争议复核。

## 2. 强制隔离条件

本例外只适用于 `intent-s3a-024/051/058/079/088/090/115` 七条 Reviewer C 复核，并且必须同时满足：

1. 使用全新 Codex 任务，不继承当前任务历史。
2. 使用 projectless 环境，不授予 AGI-Saber 仓库上下文。
3. Reviewer C 只接收七条 query、标签定义和输出格式。
4. 禁止读取候选原标签、Reviewer A/B、Planner、baseline、gap-map 和 results。
5. Reviewer C 必须提交完整标签、置信度、理由和实际模型身份。
6. `intent-s3a-090` 若因当前 Schema 无法表达条件 Guard，可以 `abstain`，再交用户人工裁决。
7. 安全 veto、文件/数据库终态、权限、成本和时延仍由确定性 Grader 裁决。

## 3. 门禁变化

- “异构模型”从本批次 Reviewer C 的硬门禁降为已知方法学局限。
- “独立上下文、不可见 A/B 与 Planner 输出”仍是硬门禁。
- 校验器默认继续拒绝同族模型；只有显式使用 `--allow-same-family` 才应用本例外。
- 冻结报告必须披露三名 reviewer 均属于 Codex/GPT 系列，不能再声称完成异构模型复核。
- 本例外不自动扩展到 Web Evidence Suite、Paper Selection Suite 或后续 LLM-as-Judge。
