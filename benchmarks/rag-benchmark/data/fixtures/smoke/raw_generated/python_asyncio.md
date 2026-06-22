# Python asyncio 底层原理与最佳实践

Python 的 asyncio 是异步 I/O 框架，基于事件循环（Event Loop）实现协程并发。虽然不如 Go goroutine 轻量（协程需要明确的 await 点），但在 I/O 密集型任务中依然能大幅提升吞吐。

## 事件循环

事件循环是 asyncio 的核心。它维护一个任务队列和一组文件描述符回调，循环执行：检查 I/O 事件 → 执行就绪回调 → 挂起等待。

```python
async def main():
    task1 = asyncio.create_task(fetch("url1"))
    task2 = asyncio.create_task(fetch("url2"))
    await asyncio.gather(task1, task2)
```

## await 与协程切换

await 是协程的挂起点。当协程遇到 await 时，控制权交还给事件循环，事件循环可以调度另一个就绪的协程。这种协作式调度不同于抢占式调度。

## 与多线程的对比

| 特性 | asyncio | 多线程 |
|------|---------|--------|
| 调度方式 | 协作式（await） | 抢占式 |
| 线程安全 | 无需锁（单线程） | 需要锁 |
| CPU 密集型 | 不适用 | 可用（受 GIL 限制） |
| I/O 密集型 | 极佳 | 良好 |

## 常见陷阱

- 不要在协程中调用阻塞的同步函数（如 requests.get），会用 run_in_executor 包装
- 小心协程泄漏：创建了 task 但未 await，task 会被垃圾回收并触发警告
- asyncio.run() 每个 Python 进程中只能调用一次（3.10+ 放宽限制）
