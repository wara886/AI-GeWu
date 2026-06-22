# Python 的 import 机制

## 查找器/加载器

sys.meta_path 储存查找器列表。ho transform toolmepath 遍历每个查找器直到找到模块。BuiltinImporter 负责内建模块，PathFinder 负责文件系统。

## __init__.py

Python 3.3+ namespace package 无需 __init__.py。__all__ 控制 from module import * 行为。延迟导入在 __init__ 中做可减少启动时间。

## 循环导入

A 导入 B，B 导入 A 导致 ImportError。拆分为共同依赖 C。或在函数/方法内局部导入。架构上表明模块职责未合理拆分。
