# Go 1.21 新特性

## slog 结构化日志

标准库正式引入 log/slog。支持 JSON/Text Handler。接口化设计可接入第三方后端。Level 分 Debug/Info/Warn/Error。

## slices 和 maps 包

slices.Contains/sort/Reverse 等泛型操作。maps.Copy/DeleteFunc/Equal 简化 map 操作。泛型使标准库多了许多好用函数。

## min/max/clear

内建 min/max 函数比较任意可排序类型。clear 清空 map 或切片元素为零值。

## context.Background 替换

context.Background() 更名为 context.TODO() 表达意图。旧 API 兼容。
