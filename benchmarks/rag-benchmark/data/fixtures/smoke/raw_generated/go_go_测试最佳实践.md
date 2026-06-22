# Go 测试最佳实践

## Table-Driven Test

Go 推荐使用表格驱动的测试风格。定义一系列输入期望对，循环执行测试。

## Mock 与 Interface

Go 通过接口实现 mock。定义小接口，测试时传入 mock 实现。gomock 和 testify/mock 是常用 mock 库。

## 覆盖率

go test -cover 查看覆盖率。单元测试应覆盖所有公开函数，集成测试覆盖主要链路。

### Table-Driven Test 示例

```g
o
```

### func TestAdd(t *testing.T) {
	tests := []struct{ a, b, want int }{
		{1, 2, 3},
		{0, 0, 0},
		{-1, 1, 0},
	}
	for _, tt := range tests {
		if got := Add(tt.a, tt.b); got != tt.want {
			t.Errorf(…) }}}

```g
o
```
