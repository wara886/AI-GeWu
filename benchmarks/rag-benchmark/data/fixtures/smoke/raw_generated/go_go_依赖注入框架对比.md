# Go 依赖注入框架对比

## wire

Google 的编译期注入。按依赖图生成 init 代码。编译期检测循环依赖。无运行时反射开销。

## dig/uber-go/fx

Uber 的运行时 DI。通过反射解析构造函数。支持命名实例/Group/装饰器。fx 框架构建完整的应用骨架。
