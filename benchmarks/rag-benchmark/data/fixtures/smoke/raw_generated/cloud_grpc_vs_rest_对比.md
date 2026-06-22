# gRPC vs REST 对比

## Protocol Buffers

gRPC 使用 protobuf 序列化，比 JSON 小 3-10 倍，序列化快 20-100 倍。.proto 文件同时是接口文档。

## 流式传输

gRPC 支持 Server Streaming、Client Streaming、Bidirectional Streaming。适合实时推送和大量数据传输。

## HTTP/2 优势

多路复用减少连接开销，头部压缩（HPACK）降低传输量，服务器推送预下发资源。
