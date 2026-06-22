# 提示注入攻击与防护

## 攻击模式

间接注入：检索到的文档含恶意指令。直接注入：User Prompt 逃逸。token 走私：用 token 边界绕过 filter。

## 防护策略

区分系统/用户/检索上下文。用特殊分隔符标识。对输出做关键词/正则过滤。彩虹分类标记每一段来源。

## 评估

Prompt Injection Benchmark（PIBench）标准化评估。Red-teaming 测试 LLM 应用的边界。防御通过率从 10% 到 90% 不等。
