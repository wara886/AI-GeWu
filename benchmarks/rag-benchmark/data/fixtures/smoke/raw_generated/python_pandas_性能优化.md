# Pandas 性能优化

## 向量化操作

避免逐行迭代（iterrows、apply）。使用向量化操作（groupby、merge）利用底层 C 实现通常快 100-1000x。

## 数据类型优化

category 类型用于有限取值的字符串列，可大幅降低内存并加速 groupby。float64 降级为 float32 在精度允许时节省一半内存。
