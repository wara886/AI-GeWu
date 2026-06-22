# Prompt Engineering 技巧

## Few-Shot 示例

在提示中给出 2-5 个输入输出示例，引导 LLM 按模式回答。示例的数量和质量影响很大。

## Chain-of-Thought

引导模型逐步推理后再给出答案。在数学和逻辑任务上显著提升准确率。可结合 Zero-shot CoT（Let's think step by step）。

## 角色设定

Prefix prompt 设定角色（你是资深工程师/老师/客服）影响回复风格和质量。角色设定中包含领域约束效果最好。
