# Python 性能分析最佳实践

## cProfile 使用

python -m cProfile -s cumulative script.py 查看耗时排序。profile 模块 API 灵活但比 cProfile 慢。pstats 排序/过滤结果。

## 火焰图

py-spy record 无侵入采样。生成 SVG 火焰图直观显示瓶颈。py-spy top 实时查看最耗时的函数。

## 优化策略

先用 profiler 定位瓶颈再优化。numpy 向量化替代 Python 循环。@lru_cache 缓存纯函数。本地变量引用减少属性查找开销。
