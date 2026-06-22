# Python GIL 深度剖析

## GIL 原理

CPython 的全局解释器锁确保同一时刻只有一个线程执行 Python 字节码。GIL 每 5ms 切换线程（sys.setswitchinterval）。IO 操作前释放 GIL，CPU 密集型不释放。

## 绕过 GIL

多进程 multiprocessing 每个进程独立 GIL。C 扩展释放 GIL。asyncio 单线程不依赖 GIL。Jython/IronPython 无 GIL。PEP 703 正逐步移除 GIL。

## 性能诊断

perf 工具检查 GIL 竞争。GIL 争抢严重时 CPU 使用率低（线程在等锁而非运算）。降低序列化/共享状态减少 GIL 压力。
