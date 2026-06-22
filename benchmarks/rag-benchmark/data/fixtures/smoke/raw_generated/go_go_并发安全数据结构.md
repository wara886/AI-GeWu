# Go 并发安全数据结构

## sync.Map

读写分离，适合读多写少的场景。读时无锁，写时通过 am 指针做脏读更新。Counter 热点场景不如 sharded Mutex。

## atomic.Value

无锁读取，适合配置热更新。Store 时要求前后类型一致。内部用 unsafe.Pointer 实现。

## channel

Go 推荐的并发通信方式。无缓冲 channel 做同步、有缓冲做队列。fan-out/fan-in 模式。nil channel 永远阻塞。
