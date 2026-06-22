# Docker 容器沙箱：安全执行 Agent 代码

AI Agent 在调用工具或执行代码时，需要安全隔离环境以防止恶意操作。Docker 容器沙箱是一种轻量且有效的方案。

## 为什么需要沙箱

LLM 生成的代码或命令可能包含：
- 文件系统破坏：rm -rf /
- 网络攻击：扫描内网或发送敏感数据
- 资源耗尽：fork bomb 或无限循环

沙箱在独立容器中执行，限制网络、文件系统挂载和资源配额。

## 沙箱生命周期

1. 启动沙箱容器（含指定镜像、挂载卷、环境变量）
2. Agent 通过 API 发送执行命令
3. 容器内执行，返回 stdout/stderr
4. 超时或完成后销毁容器

## 资源限制

通过 Docker 的参数限制资源使用：

```bash
docker run --memory="512m" --cpus="1" --network=none --timeout=30
```

- --memory：最大内存使用量
- --cpus：CPU 核心数
- --network=none：禁用网络
- --read-only：只读文件系统
- --pids-limit=100：限制进程数

## 关键实现

AGI-saber 的 DockerExecutor 类封装了完整的容器管理逻辑。支持同步和异步两种执行模式，通过 timeout 参数控制单次命令执行时长。容器运行状态通过 TaskMonitor 线程实时检测。

安全策略配置化，允许为不同信任级别的任务设定不同限制级别。
