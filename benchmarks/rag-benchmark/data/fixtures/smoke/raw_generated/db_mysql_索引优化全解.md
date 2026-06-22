# MySQL 索引优化全解

## B+Tree 原理

MySQL InnoDB 使用 B+Tree 索引。非叶子节点只存键值，叶子节点存完整行数据。高度 3-4 层可支持亿级数据。

## 联合索引

按最左前缀原则使用。where a=1 and b=2 走 (a,b) 索引。跳过多列的条件可能导致索引失效。

## 查询优化器

EXPLAIN 查看执行计划。type 列从 ALL->index->range->ref->eq_ref->const 依次更好。rows 列预估扫描行数。
