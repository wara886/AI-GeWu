# 排序算法对比

## 快速排序

平均 O(n log n)，最差 O(n²)。原地排序。选取 Pivot 后分区。Go 的 sort.Slice 使用改进版快排。

## 归并排序

稳定、O(n log n)。需要 O(n) 额外空间。适合外部排序（磁盘数据排序）。

## Timsort

归并 + 插入的混合排序。Python sorted() 和 Java Arrays.sort() 的默认算法。对部分有序数据表现优异。
