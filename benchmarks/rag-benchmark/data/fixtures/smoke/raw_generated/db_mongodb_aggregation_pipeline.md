# MongoDB Aggregation Pipeline

## Stage 链

$match 过滤→$group 聚合→$sort 排序→$project 投影。$match 应尽量前置减少后续处理量。

## $lookup 关联

类似 SQL JOIN。在聚合管道的单 stage 中执行左外连接。大数据量性能差，建议在应用层关联。
