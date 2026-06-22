# Function Calling 评估基准

## Berkeley Function Calling Leaderboard

评估模型按 Schema 正确调用工具的能力。多轮交互模拟真实场景。参数类型/必选/枚举/嵌套都是挑战。

## Evaluating Overlap

工具名相似易混淆。参数类型错误（number 给了 string）。多参数调用顺序无影响。可选参数缺失应 fallback。
