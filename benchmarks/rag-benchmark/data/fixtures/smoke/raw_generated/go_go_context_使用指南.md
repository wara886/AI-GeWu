# Go Context 使用指南

## Context 树结构

Go 的 context 包用于传递截止时间、取消信号和请求范围的值。context.Background() 是根节点，context.WithCancel、WithTimeout、WithValue 派生子 context。

## 超时控制

使用 context.WithTimeout 设置自动取消时间。http.Request 的 Context 会在客户端断开连接时自动取消。

## 传递值

context.WithValue 可传递请求范围的元数据，但不应替代函数参数传递业务数据。

### 创建带超时的 Context

```g
o
```

### ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
defer cancel()

```g
o
```
