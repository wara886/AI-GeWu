# MongoDB Change Streams

## 原理

基于 oplog 的不可变事件流。insert/update/replace/delete/invalidate。支持 $match/$project 过滤。

## 使用场景

实时同步到 ES。事件驱动架构（触发器）。监听数据变更做缓存失效。

## 注意事项

不支持多集合关联。永久监听需要 resume token。Change Stream 依赖复制集。
