# Go 错误处理最佳实践

## 错误语义

error 是接口，实现 Error() string 即满足。New 创建简单错误，fmt.Errorf 加格式化。%w wrap 错误链，errors.Is/As 遍历链查找。

## 错误分类

哨兵错误（Sentinel）：io.EOF。类型错误：os.PathError 含 Path/Op/Err。透明错误：只关心是否成功不关心原因。

## panic vs error

panic 用于真正的不变量违反，如 nil 解引用。常规错误用 error 返回。recover 仅限 goroutine 顶层的 defer。不可能恢复的错 panic。

## 错误追踪

github.com/pkg/errors 的 WithStack 给错误附加栈信息。Go 1.20 fmt.Errorf %w 支持多个 error wrap。第三方库如 go-multierror 支持错误聚合。
