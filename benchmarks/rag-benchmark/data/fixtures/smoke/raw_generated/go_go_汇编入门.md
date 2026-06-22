# Go 汇编入门

## Plan 9 汇编

Go 的汇编器使用 Plan 9 风格而非 AT&T/Intel。MOVQ 移动 8 字节，ADDQ 加 8 字节。SB(Static Base) 为全局符号，SP(Stack Pointer) 为局部变量。

## 函数调用规约

参数通过栈传递而非寄存器（不同 C）。返回值在栈上参数之上。FP(Frame Pointer) 引用函数参数和返回值。

## 性能优化技巧

热路径用汇编避免边界检查。memclr/memmove 等底层操作用汇编效率最高。但 Go 编译器不断优化，通常先确认 profiler 瓶颈再考虑汇编。
