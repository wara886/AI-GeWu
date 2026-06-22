# ID 生成器设计

## Snowflake

Twitter 雪花算法：1bit 保留 + 41bit 毫秒时间戳 + 10bit 机器 ID + 12bit 序列号。单机每毫秒 4096 ID。

## UUID v4

128bit 随机 ID。无需协调，适合分布式场景。缺点是无序、不易存储（36 字符字符串）。

## Leaf 方案

美团 Leaf 支持 Segment（号段模式）和 Snowflake 两种模式。Segment 模式预取号段到内存。
