# MySQL 执行计划深度解读

## type 访问方法

system > const > eq_ref > ref > range > index > ALL。全表扫描不一定差（小表）。range 走索引范围扫描。ref 做等值匹配。

## Extra 信息

Using index（覆盖索引不回表）、Using filesort（额外排序）、Using temporary（临时表）、Using where（索引下推后过滤）。Using index condition（ICP 优化减少回表）。

## 索引选择

优化器基于行数预估和成本估算选择。ANALYZE TABLE 更新统计信息。索引提示 FORCE INDEX 绕过不佳优化器选择。
