# Go 定时器实现原理

## 四叉堆

Go runtime 所有定时器挂在四叉堆上。每个 P 独立 timer 堆减少锁竞争。四叉堆比二叉堆树矮一半，O(log n) 插入删除。

## timer 坑

time.After 不 cancel 生成大量定时器泄漏。正确做法用 time.NewTimer + Stop + Reset。time.Tick 永久泄漏，改用 time.NewTicker 明确 Stop。

## 精度

Go timer 精度受事件循环影响，一般 1-15ms 延迟。实时性要求用 libtask 或 CGO。多 P 下 timer 精确度更高。
