# Redis 内存淘汰策略

## noeviction

内存满返回错误，不淘汰。用于缓存重要数据。

## volatile-lru/allkeys-lru

least recently used 淘汰。适合缓存场景。volatile 只淘汰有过期设置的 key。

## volatile-ttl

淘汰 TTL 最小的 key。需设置过期时间。LFU（least frequently used）淘汰访问频率最低的 key。
