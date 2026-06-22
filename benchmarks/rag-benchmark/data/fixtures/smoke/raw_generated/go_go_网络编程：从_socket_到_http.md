# Go 网络编程：从 socket 到 HTTP

## net.Conn 接口

Read/Write/Close/LocalAddr/RemoteAddr 五个方法构成 Conn 接口。net.Dial 连接 TCP/UDP/Unix socket。非阻塞 I/O 通过 goroutine + epoll/kqueue 实现。

## HTTP 客户端

http.Client 含 Transport、CheckRedirect、Jar、Timeout 四个核心字段。Transport 维护连接池（MaxIdleConnsPerHost 默认 2 可能成为瓶颈）。推荐设置合理的 Timeout，防止 goroutine 泄漏。

## 自定义 Transport

配置 MaxIdleConns=100、MaxIdleConnsPerHost=10 提升连接复用率。IdleConnTimeout 默认 90s 关闭空闲连接。TLSHandshakeTimeout 和 ResponseHeaderTimeout 避免慢客户端。

## Graceful Shutdown

http.Server.Shutdown(ctx) 等待活跃连接处理完毕后关闭。配合 signal.Notify 捕获 SIGINT/SIGTERM。超时后 Shutdown 返回 ctx 超时错误并强制关闭。
