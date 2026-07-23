# S3 LLM-as-Judge 增补 v1.0

日期：2026-07-23
状态：S3.0 规格生效，尚未运行正式 Judge

本增补不修改 Claude 交接的 `llm_judge_spec.md` 原始设计稿。原稿关于语义维度、弃权、确定性评分红线、JSON 输出和多 Trial 聚合的规则继续适用；以下规则覆盖原稿中“被测系统固定为 MiMo”的旧假设。

1. 被测模型不写死为供应商；每个 Trial 必须记录实际 `provider/model/prompt_version`。
2. Judge 必须与被测模型、候选生成模型及其会话隔离。
3. 当前 S2 基线被测模型为 OpenAI-compatible `gpt-5.6-terra`，正式 Judge 不能使用同一模型实例。
4. Judge 模型、版本、Prompt Hash、校准集结果和每次 Trial 的随机呈现顺序都必须进入结果元数据。
5. 若找不到满足异源要求的 Judge，本轮语义评分标记为 `not_run`，不能用同源模型结果替代。
