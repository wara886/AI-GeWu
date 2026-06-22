# Dockerfile 最佳实践

## 多阶段构建

第一阶段编译，第二阶段只 COPY 产物。最终镜像仅含运行时依赖。Go 编译的镜像可从 1.2GB 降到 15MB。

## 减少层数

RUN 命令用 && 合并。不必要的包安装后用 rm -rf 清理。.dockerignore 排除无关文件。

### 多阶段 Dockerfile

```d
o
```

### FROM golang:1.22 AS builder
WORKDIR /app
COPY . .
RUN go build -o /app/server

FROM alpine:3.19
COPY --from=builder /app/server /server
CMD ["/server"]

```d
o
```
