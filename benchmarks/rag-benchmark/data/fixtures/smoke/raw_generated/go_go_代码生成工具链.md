# Go 代码生成工具链

## go generate

//go:generate 注释触发代码生成。常见工具：stringer（生成 String()）、mockgen（生成 mock）、protoc（生成 pb）。

## codegen 实践

代码生成 vs 反射：codegen 无运行时开销，类型安全。yacc/golex 解析 DSL。genny 泛型模板（1.18 前替代方案）。
