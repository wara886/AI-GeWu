# Go Goroutine 并发模式详解

Go 语言的 goroutine 是轻量级线程，由 Go runtime 管理，栈初始仅几 KB，可动态增长。相比 OS 线程，goroutine 创建和切换开销极低，典型 Go 服务可轻松承载数十万 goroutine。

## 基础模式：WaitGroup

sync.WaitGroup 用于等待一组 goroutine 完成。调用 Add 增加计数器，Done 递减，Wait 阻塞直到计数器归零。

```go
var wg sync.WaitGroup
for i := 0; i < 10; i++ {
    wg.Add(1)
    go func(id int) {
        defer wg.Done()
        doWork(id)
    }(i)
}
wg.Wait()
```

## Channel 通信模式

Channel 是 Go 的 CSP 核心原语。无缓冲 channel 同步通信，有缓冲 channel 异步。

### Fan-Out / Fan-In

Fan-Out 将任务分发到多个 worker goroutine，Fan-In 将结果合并回一个 channel。

```go
jobs := make(chan int, 100)
results := make(chan int, 100)

// Fan-Out: 启动 5 个 worker
for w := 0; w < 5; w++ {
    go worker(jobs, results)
}

// Fan-In: 在另一个 goroutine 收集结果
go func() {
    for r := range results {
        fmt.Println(r)
    }
}()
```

### Select 多路复用

select 语句可同时等待多个 channel 操作，用于超时控制、非阻塞通信和 graceful shutdown。

```go
select {
case msg := <-ch1:
    handle(msg)
case <-time.After(5 * time.Second):
    fmt.Println("timeout")
case <-ctx.Done():
    fmt.Println("cancelled")
}
```

## Worker Pool 模式

固定数量 worker 处理任务队列，控制并发度，防止资源耗尽。这是 Go 服务端最常用的并发模式之一。

## 注意事项

- 不要通过共享内存通信，而要通过通信共享内存
- 使用 `go run -race` 检测数据竞争
- 每个 goroutine 内部应可被 context 取消
- 确保 channel 有明确的关闭策略，防止 goroutine 泄漏
