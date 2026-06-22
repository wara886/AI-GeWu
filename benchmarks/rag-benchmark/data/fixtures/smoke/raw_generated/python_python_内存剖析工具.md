# Python 内存剖析工具

## tracemalloc

Python 3.4+ 内置。跟踪每次内存分配的栈回溯。get_traced_memory 显示当前/峰值内存。快照对比定位泄漏。

## objgraph

可视化对象引用图。show_backrefs 定位循环引用导致的内存泄漏。gc.get_objects 枚举所有 GC 跟踪对象。

## fil-profile

内存分析器 filprofiler 逐行显示内存使用。适合定位 numpy/pandas 大数据操作的内存峰值。
