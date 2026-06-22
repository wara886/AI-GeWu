# PostgreSQL 物理存储

## 页面结构

PG 存储以 8KB 页面为单位。每个页面包含行数据、空闲空间和行指针数组。VACUUM 回收更新/删除产生的空闲空间。

## MVCC 实现

每个行头标有 xmin/xmax 两个事务 ID。INSERT 设 xmin=当前事务，DELETE 设 xmax。SELECT 通过事务快照判断可见性。

## TOAST 机制

大字段（>2KB）自动压缩到 TOAST 表。查询不涉及大字段时只读主表，避免 IO 开销。
