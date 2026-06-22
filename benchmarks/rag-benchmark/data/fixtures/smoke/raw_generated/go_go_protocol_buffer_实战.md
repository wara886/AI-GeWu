# Go Protocol Buffer 实战

## proto3 语法

syntax = proto3 要求所有字段可选，默认零值不序列化。map 类型支持任意 KV。oneof 共用内存空间。enum 第一值必须为 0。

## gRPC 流式调用

ServerStreaming：服务端推送。ClientStreaming：客户端上传。BidirectionalStreaming：双向实时通信。流控制基于 HTTP/2 的窗口大小。

## 性能优化

重用 proto.Marshal 缓冲区减少分配。创建 proto.Message 实例池（sync.Pool）复用。避免 repeated 字段频繁 append 扩容。使用 proto.Unmarshal 而不是 json.Unmarshal 快 5-10 倍。
