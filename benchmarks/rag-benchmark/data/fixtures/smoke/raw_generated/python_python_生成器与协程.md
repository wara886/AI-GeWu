# Python 生成器与协程

## yield 关键字

生成器函数在每次 yield 时暂停，下次调用 __next__ 从暂停点继续。用于惰性求值和大数据流处理。

## yield from

yield from 委托部分操作到子生成器。在协程中用于等待子协程完成。

## 协程演进

PEP 342 增加 send/throw/close 使生成器可双向通信。PEP 380 增加 yield from。asyncio 基于协程实现异步 I/O。
